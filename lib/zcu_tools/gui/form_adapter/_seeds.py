"""Template seed expansion uses public static defaults and captured source APIs."""

from collections.abc import Iterator, Mapping
from copy import deepcopy
from typing import Literal, get_args, get_origin

from pydantic import BaseModel, JsonValue
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefinedType

from zcu_tools.cfg_model import (
    ConfigBase,
    Expr,
    Hidden,
    Slot,
    Template,
    TemplateDef,
    TemplateSeed,
    expand_path,
)
from zcu_tools.gui.form import FormEnv, FormWritePath, static_defaults
from zcu_tools.gui.form._structure import list_model, selected
from zcu_tools.gui.session.parameters import ModuleSlotError
from zcu_tools.resources.entry import RoleResolutionError

from ._types import branch_tag, model_members, type_tag
from .input_types import LibraryRef, content_models, ref_type


class IncompatibleSlotFamilyError(ValueError):
    """A captured Slot selects a Spec outside the Form field's allowed families.

    slot_path is the Slot's source path after placeholder binding.
    """

    slot_path: str

    def __init__(self, slot_path: str) -> None:
        self.slot_path = slot_path
        super().__init__(f"Slot {slot_path!r} has incompatible module family")


def slot_key(slot: Slot, env: FormEnv, *, waveform: bool = False) -> str | None:
    path = expand_path(slot.path)
    if env.library is None:
        return None
    keys = env.library.waveform_keys() if waveform else env.library.module_keys()
    if not path.startswith("$") and path in keys:
        return path
    if env.parameters is None:
        return None
    try:
        key = env.parameters.library_key(path)
    except (ModuleSlotError, RoleResolutionError):
        return None
    return key if key in keys else None


def scalar_seed(seed: TemplateSeed) -> JsonValue:
    if isinstance(seed, Hidden):
        if isinstance(seed.value, PydanticUndefinedType):
            raise ValueError("Hidden module seeds require an explicit literal value")
        return scalar_seed(seed.value)
    if isinstance(seed, Expr):
        return {"expr": seed.text}
    if isinstance(seed, complex):
        return {"__complex__": [seed.real, seed.imag]}
    if isinstance(seed, Slot):
        raise TypeError("Slot seeds require captured source resolution")
    if isinstance(seed, list):
        return [
            {name: scalar_seed(value) for name, value in item.items()} for item in seed
        ]
    return seed


def declaration_seed(seed: TemplateSeed) -> JsonValue:
    """Retain Hidden metadata only in the private model-declaration seed tree.

    Actual input uses scalar_seed instead, so this marker never becomes input.
    """
    value = scalar_seed(seed)
    return {"hidden": True, "value": value} if isinstance(seed, Hidden) else value


def set_path(data: dict[str, JsonValue], path: str, value: JsonValue) -> None:
    parts = path.split(".")
    if not all(parts):
        raise ValueError(f"Invalid seed path {path!r}")
    parent = data
    for part in parts[:-1]:
        if part not in parent:
            parent[part] = {}
        child = parent[part]
        if not isinstance(child, dict):
            raise ValueError(f"Seed path traverses a non-inline field: {path!r}")
        parent = child
    parent[parts[-1]] = value


def reference_paths(
    model: type[BaseModel], data: Mapping[str, JsonValue], prefix: FormWritePath = ()
) -> Iterator[FormWritePath]:
    """Yield the path of each field in a draft that holds a library reference."""
    for name, info in model.model_fields.items():
        value, element = data.get(name), list_model(info)
        rows = [((*prefix, name), selected(info, value), value)]
        if element is not None and isinstance(value, list):
            rows = [((*prefix, name, i), element, item) for i, item in enumerate(value)]
        for path, child, item in rows:
            if child is None or not isinstance(item, dict):
                continue
            if issubclass(child, LibraryRef):
                yield path
            else:
                yield from reference_paths(child, item, path)


def persistent_input(
    model: type[BaseModel], data: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Return a draft as a Spec stores it: each reference becomes its key string.

    Other data, including expressions, invalid values and unknown fields, is
    copied unchanged. A reference without a string name stays an object.
    """
    fields = model.model_fields
    return {
        name: _persistent_value(fields[name], value)
        if name in fields
        else deepcopy(value)
        for name, value in data.items()
    }


def _persistent_value(info: FieldInfo, value: JsonValue) -> JsonValue:
    element = list_model(info)
    if element is not None and isinstance(value, list):
        return [
            persistent_input(element, item) if isinstance(item, dict) else item
            for item in value
        ]
    child = selected(info, value)
    if child is None or not isinstance(value, dict):
        return deepcopy(value)
    key = value.get("name")
    if issubclass(child, LibraryRef) and isinstance(key, str):
        return key
    return persistent_input(child, value)


def selected_model(
    annotation: object, data: Mapping[str, JsonValue]
) -> type[BaseModel]:
    """Choose the branch data belongs to; a sole content model needs no tag."""
    ref = ref_type(annotation)
    if ref is not None and data.get(ref.tag) == "ref":
        return ref
    models = content_models(annotation)
    if len(models) == 1:
        return models[0]
    tag = branch_tag(models)
    matches = [
        model
        for model in models
        if tag is not None
        and tag in data
        and data[tag] in get_args(model.model_fields[tag].annotation)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one tagged inline Spec branch, got {dict(data)!r}")
    return matches[0]


def spec_model(annotation: object, spec: ConfigBase) -> type[BaseModel] | None:
    """Return the input model generated for spec's family, or None outside the field."""
    return next(
        (m for m in content_models(annotation) if issubclass(m, type(spec))), None
    )


def supported_input(
    model: type[BaseModel], data: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Project a validated persistent Spec dump onto its generated input model.

    data must dump a Spec of model's family. Fields absent from model are the
    generator's unsupported module fields; their stored values are discarded,
    so conversion restores Spec defaults. Child key strings become references.
    Scalar leaves are copied. data is not modified.
    """
    result: dict[str, JsonValue] = {}
    for name, value in data.items():
        if name not in model.model_fields:
            continue
        annotation = model.model_fields[name].annotation
        ref = ref_type(annotation)
        if ref is not None and isinstance(value, str):
            result[name] = ref.draft(value)
        elif isinstance(value, dict) and content_models(annotation):
            result[name] = supported_input(selected_model(annotation, value), value)
        else:
            result[name] = value
    return result


def spec_input(model: type[BaseModel], spec: ConfigBase) -> dict[str, JsonValue]:
    """Copy a captured Spec into model's draft shape; its None values stay absent."""
    return supported_input(model, spec.model_dump(mode="json", exclude_none=True))


def disabled_model_defaults(model: type[BaseModel]) -> dict[str, JsonValue]:
    """Make default-None model unions explicit for generated selector display.

    Required nullable fields stay missing. Scalar None defaults keep the core
    static-default policy, allowing before validators to derive ordinary values.
    """
    return {
        name: None
        for name, info in model.model_fields.items()
        if info.default is None and len(model_members(info.annotation, BaseModel)) > 1
    }


def unsupported_module_field(name: str, info: FieldInfo) -> bool:
    """Exclude optional annotations from editable input, not from persistent Specs."""
    return not info.is_required() and name == "metadata"


def _persistent_defaults(model: type[BaseModel]) -> dict[str, JsonValue]:
    """Fill editable defaults without turning omitted annotations into seeds."""
    defaults = {
        name: value
        for name, value in static_defaults(model).items()
        if not unsupported_module_field(name, model.model_fields[name])
    }
    return disabled_model_defaults(model) | persistent_input(model, defaults)


def complete_input(
    model: type[BaseModel],
    authored: Mapping[str, JsonValue],
    *,
    path: tuple[str, ...] = (),
) -> dict[str, JsonValue]:
    """Overlay persistent Spec JSON with defaults, before supported_input.

    Report ambiguous inline field paths. Child keys stay strings here. Seeds for fields
    absent from the generated model, including unsupported module fields,
    raise ValueError with their dotted paths under path.
    """
    unknown = authored.keys() - model.model_fields.keys()
    if unknown:
        paths = sorted(".".join((*path, name)) for name in unknown)
        raise ValueError(f"Unknown or unsupported seeds for {model.__name__}: {paths}")
    data = _persistent_defaults(model)
    data.update(authored)
    for name, value in tuple(data.items()):
        info = model.model_fields[name]
        annotation = info.annotation
        if get_origin(annotation) is list:
            element = get_args(annotation)[0]
            if (
                isinstance(element, type)
                and issubclass(element, BaseModel)
                and isinstance(value, list)
            ):
                data[name] = [
                    complete_input(element, item, path=(*path, name, str(index)))
                    if isinstance(item, dict)
                    else item
                    for index, item in enumerate(value)
                ]
        if (
            name in {"type", "style"}
            and get_origin(info.annotation) is Literal
            and value not in get_args(info.annotation)
        ):
            raise ValueError(f"Unknown {name} tag: {value!r}")
        if (
            isinstance(value, dict)
            and "expr" not in value
            and content_models(annotation)
        ):
            child_path = (*path, name)
            try:
                child = selected_model(annotation, value)
            except ValueError as exc:
                raise ValueError(
                    f"{'.'.join(child_path)}: Cannot select inline Spec discriminator; "
                    "supply a tag when the Spec has no static default"
                ) from exc
            data[name] = complete_input(child, value, path=child_path)
    return data


def _captured_child(
    annotation: object, ref: type[LibraryRef], key: str, env: FormEnv
) -> dict[str, JsonValue]:
    """Copy a child key into supported persistent JSON of its declared family.

    annotation is the generated child field and ref its reference type. Only its captured Spec is read;
    descendants remain keys and assets are not accessed. Missing capture/key,
    incompatible families and source failures propagate to the Form caller.
    """
    spec = ref.read(key, env)
    model = spec_model(annotation, spec)
    if model is None:
        raise ValueError(f"Incompatible library family for {key!r}")
    return persistent_input(model, spec_input(model, spec))


def set_slot_path(
    model: type[BaseModel],
    data: dict[str, JsonValue],
    path: str,
    value: JsonValue,
    env: FormEnv,
) -> None:
    """Set a persistent Slot override, copying only traversed child keys inline.

    model describes data's generated editable family. path uses dotted Spec
    fields. Inline children keep their existing data;
    a captured child key is replaced by a detached supported Spec copy before
    descending. Other keys and the captured library remain unchanged. Invalid
    paths, missing keys, family mismatches and source failures propagate.
    """
    parts = path.split(".")
    if not all(parts):
        raise ValueError(f"Invalid seed path {path!r}")
    parent = data
    for part in parts[:-1]:
        if part not in model.model_fields:
            raise ValueError(f"Unknown seed path {path!r}")
        annotation = model.model_fields[part].annotation
        child = parent.get(part, {})
        if isinstance(child, str) and (ref := ref_type(annotation)) is not None:
            child = _captured_child(annotation, ref, child, env)
        if not isinstance(child, dict):
            raise ValueError(f"Seed path traverses a non-inline field: {path!r}")
        parent[part] = child
        model = selected_model(annotation, child)
        parent = child
    if parts[-1] not in model.model_fields:
        raise ValueError(f"Unknown seed path {path!r}")
    parent[parts[-1]] = value


def _path_annotation(
    model: type[BaseModel], data: Mapping[str, JsonValue], path: str
) -> object:
    head, separator, rest = path.partition(".")
    if head not in model.model_fields:
        raise ValueError(f"Unknown seed path {path!r}")
    annotation = model.model_fields[head].annotation
    if not separator:
        return annotation
    child = data.get(head, {})
    if not isinstance(child, dict):
        raise ValueError(f"Seed path requires inline object: {path!r}")
    return _path_annotation(selected_model(annotation, child), child, rest)


def _complete_template_input(
    model: type[BaseModel], authored: Mapping[str, JsonValue], template_id: str
) -> dict[str, JsonValue]:
    """Complete Spec input and identify its template in startup diagnostics."""
    try:
        return complete_input(model, authored)
    except ValueError as exc:
        raise ValueError(f"Template {template_id!r}: {exc}") from exc


def template_input(
    template: Template,
    catalog: Mapping[str, TemplateDef],
    expected: tuple[type[BaseModel], ...],
    env: FormEnv | None,
) -> dict[str, JsonValue]:
    if template.id not in catalog:
        raise ValueError(f"Unknown template {template.id!r}")
    definition = catalog[template.id]
    compatible = tuple(
        model for model in expected if issubclass(model, definition.module)
    )
    if len(compatible) != 1:
        raise ValueError(
            f"Template {template.id!r} has incompatible module {definition.module.__name__}"
        )
    model = compatible[0]
    # Catalog binding validates structure before input expansion.
    seeds = (
        dict(definition.seeds)
        if env is None
        else definition.expanded_seeds(bindings=template.bindings)
    )
    seeds.update(template.set)
    data: dict[str, JsonValue] = {}
    for path, seed in seeds.items():
        if not isinstance(seed, Slot):
            set_path(data, path, scalar_seed(seed))
    # Fill each row from the original Spec before a shared input declaration
    # removes static defaults for any expression-authored position.
    data = _complete_template_input(
        model,
        _complete_template_input(definition.module, data, template.id),
        template.id,
    )
    for path, seed in seeds.items():
        if isinstance(seed, Slot):
            annotation = _path_annotation(model, data, path)
            allowed = model_members(annotation, ConfigBase)
            if not allowed:
                raise ValueError(f"Slot seed requires a module field: {path!r}")
            if (
                env is not None
                and (value := nested_slot(seed, allowed, env)) is not None
            ):
                set_path(data, path, value)
    return _complete_template_input(model, data, template.id)


def template_seed_tree(
    template: Template, catalog: Mapping[str, TemplateDef]
) -> dict[str, JsonValue]:
    """Derive field requirements from authored seed kinds, not actual input.

    Call after template_input validates IDs, families and paths.
    Literal overrides replace earlier Expr seeds. Source lookup and binding
    expansion do not change field requirements and are deferred to input creation.
    """
    seeds = dict(catalog[template.id].seeds)
    seeds.update(template.set)
    data: dict[str, JsonValue] = {}
    for path, seed in seeds.items():
        if isinstance(seed, Slot):
            nested: dict[str, JsonValue] = {}
            for child_path, value in seed.set.items():
                set_path(nested, child_path, declaration_seed(value))
            set_path(data, path, nested)
        else:
            set_path(data, path, declaration_seed(seed))
    return data


def nested_slot(
    slot: Slot,
    expected: tuple[type[BaseModel], ...],
    env: FormEnv,
) -> JsonValue:
    key = slot_key(slot, env)
    if key is not None and env.library is not None:
        spec = env.library.module_spec(key)
        if type_tag(type(spec)) not in {type_tag(model) for model in expected}:
            raise IncompatibleSlotFamilyError(slot.path)
        if not slot.copy:
            return key
        model = next(
            model for model in expected if type_tag(model) == type_tag(type(spec))
        )
        data = persistent_input(model, spec_input(model, spec))
        for path, seed in slot.set.items():
            set_slot_path(model, data, path, scalar_seed(seed), env)
        return data
    return None
