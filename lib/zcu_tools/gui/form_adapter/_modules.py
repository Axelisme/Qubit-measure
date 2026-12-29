"""Family-limited persistent module inputs and native cfg materialization."""

from collections.abc import Mapping
from copy import deepcopy
from functools import partial
from types import UnionType, new_class
from typing import (
    Annotated,
    ClassVar,
    Literal,
    TypeAliasType,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel, Field, JsonValue, create_model
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined
from qick.asm_v2 import QickParam

from zcu_tools.cfg_model import (
    AbsModuleCfg,
    AbsWaveformCfg,
    ConfigBase,
    ModuleCfgFactory,
    ModuleSpec,
    Slot,
    Template,
    TemplateDef,
    WaveformCfgFactory,
    WaveformSpec,
)
from zcu_tools.gui.form import (
    Display,
    FormCommandContext,
    FormCommandResult,
    FormCommandSnapshot,
    FormEnv,
    FormModel,
    FormPath,
    Option,
    OptionCommand,
    static_defaults,
)
from zcu_tools.program.v2.modules import AbsModuleCfg as NativeModuleBase
from zcu_tools.program.v2.modules import ModuleCfgFactory as NativeModuleFactory
from zcu_tools.program.v2.modules.waveform import AbsWaveformCfg as NativeWaveformBase
from zcu_tools.program.v2.modules.waveform import (
    WaveformCfgFactory as NativeWaveformFactory,
)

from ._converters import model_converters
from ._display import field_display
from ._seeds import (
    IncompatibleSlotFamilyError,
    complete_input,
    declaration_seed,
    persistent_input,
    scalar_seed,
    selected_model,
    set_path,
    set_slot_path,
    slot_key,
    spec_input,
    spec_model,
    supported_input,
    template_input,
    template_seed_tree,
    unsupported_module_field,
)
from ._types import annotated_type, members, model_members, union_type
from .input_types import (
    LibraryRef,
    ModuleRef,
    WaveformRef,
    content_models,
    ref_type,
)


def module_specs(annotation: object) -> tuple[type[ConfigBase], ...]:
    real = tuple(member for member in members(annotation) if member is not type(None))
    if not real or not all(
        isinstance(member, type)
        and issubclass(
            member, (AbsModuleCfg, NativeModuleBase, AbsWaveformCfg, NativeWaveformBase)
        )
        for member in real
    ):
        return ()
    specs: list[type[ConfigBase]] = []
    for model in real:
        if not isinstance(model, type) or not issubclass(model, BaseModel):
            raise TypeError("Module member must be a Pydantic model")
        tag = _spec_tag(model)
        if tag not in _SPEC_BY_TAG:
            raise ValueError(f"No persistent Spec for module {model.__name__}")
        specs.append(_SPEC_BY_TAG[tag])
    return tuple(specs)


_PERSISTENT_SPECS = (
    *model_members(ModuleSpec, ConfigBase),
    *model_members(WaveformSpec, ConfigBase),
)


def _spec_tag(model: type[BaseModel]) -> tuple[str, str]:
    for name, info in model.model_fields.items():
        if get_origin(info.annotation) is Literal:
            tags = get_args(info.annotation)
            if len(tags) == 1 and isinstance(tags[0], str):
                return name, tags[0]
    raise ValueError(f"Model needs a literal string tag: {model.__name__}")


_SPEC_BY_TAG = {_spec_tag(model): model for model in _PERSISTENT_SPECS}


def _editable_kinds(annotation: object) -> tuple[type[BaseModel], ...]:
    """Return content models that have a field to edit besides their tag."""
    return tuple(
        model
        for model in content_models(annotation)
        if model.model_fields.keys() - {"type", "style"}
    )


def _reference_or(
    models: tuple[type[BaseModel], ...],
    specs: tuple[type[ConfigBase], ...],
    *,
    checked: bool,
) -> object:
    """Build one tagged field that holds a library reference or one of models.

    specs and checked configure the reference, as LibraryRef describes them.
    """
    base = WaveformRef if set(specs) <= set(members(WaveformSpec)) else ModuleRef
    ref = create_model(base.__name__, __base__=base)
    ref.specs, ref.checked = specs, checked
    return annotated_type(union_type((ref, *models)), Field(discriminator=ref.tag))


def reference_options(annotation: object, env: FormEnv) -> tuple[Option, ...]:
    """List None, captured keys and inline kinds of a module or waveform field.

    Keys follow the reference's families in the fixed env, each with its
    to_inline command. Inline values select the family tag; the converter
    supplies the rest. Kinds without editable fields get no option.
    """
    ref = ref_type(annotation)
    if ref is None:
        raise TypeError("Reference options require a module or waveform field")
    options = [Option("None", None)] if type(None) in members(annotation) else []
    for key in ref.keys(env):
        copy = partial(_copy_spec, ref, key, annotation, env)
        command = OptionCommand("to_inline", "Convert to inline", copy)
        options.append(Option(key, ref.draft(key), commands=(command,)))
    kinds = _editable_kinds(annotation)
    for kind in kinds:
        tag, value = _spec_tag(kind)
        label = "Inline" if len(kinds) == 1 else f"Inline: {value}"
        options.append(Option(label, {tag: value}, fields=kind))
    return tuple(options)


def _copy_spec(
    ref: type[LibraryRef],
    key: str,
    annotation: object,
    env: FormEnv,
    _snapshot: FormCommandSnapshot,
    _context: FormCommandContext,
) -> FormCommandResult:
    """Copy one captured persistent key into supported detached input.

    No materialization or asset read occurs; child keys stay keys. Source
    faults and wrong families propagate before the caller can publish a write.
    """
    spec = ref.read(key, env)
    model = spec_model(annotation, spec)
    if model is None:
        raise ValueError(f"Incompatible library family for {key!r}")
    tag, value = _spec_tag(model)
    return FormCommandResult({tag: value}, model, spec_input(model, spec))


def _editable(annotation: object, seeds: Mapping[str, JsonValue]) -> object:
    if model_members(annotation, BaseModel) and (
        str in members(annotation) or ref_type(annotation) is not None
    ):
        return _child_reference(annotation, seeds)
    if isinstance(annotation, TypeAliasType):
        return _editable(annotation.__value__, seeds)
    args = get_args(annotation)
    origin = get_origin(annotation)
    if origin is Annotated:
        result = _editable(args[0], seeds)
        for metadata in args[1:]:
            result = annotated_type(result, metadata)
        return result
    if origin in (Union, UnionType):
        items = tuple(
            _editable(member, seeds) for member in args if member is not QickParam
        )
        return union_type(items)
    if origin is list:
        (element,) = args
        if isinstance(element, type) and issubclass(element, BaseModel):
            annotation = list[editable_spec(element, seeds)]
    elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
        annotation = editable_spec(annotation, seeds)
    return annotation


def _child_reference(annotation: object, seeds: Mapping[str, JsonValue]) -> object:
    """Turn a Spec's key-or-model child into a tagged field, retaining None.

    A Spec keeps child keys as written, so this reference is not checked
    against the capture. Re-derivation for a template passes an annotation
    that already has a reference.
    """
    models = tuple(editable_spec(m, seeds) for m in content_models(annotation))
    specs = tuple(
        spec
        for spec in _PERSISTENT_SPECS
        if any(issubclass(model, spec) for model in models)
    )
    field = _reference_or(models, specs, checked=False)
    if type(None) in members(annotation):
        return union_type((field, type(None)))
    return field


def _spec_display(name: str, info: FieldInfo) -> Display | None:
    """Adapter-owned structural tags remain hidden even at a standalone Spec root."""
    display = field_display(info)
    if (
        name in ("type", "style")
        and get_origin(info.annotation) is Literal
        and len(get_args(info.annotation)) == 1
    ):
        return (display or Display()).overlay(Display(hidden=True))
    return display


def _list_seed_fields(rows: list[JsonValue]) -> dict[str, JsonValue]:
    """Share expression requirements without borrowing a position's defaults."""
    fields: dict[str, JsonValue] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for name, value in row.items():
            previous = fields.get(name)
            if isinstance(previous, list) and isinstance(value, list):
                fields[name] = [*previous, *value]
            elif not (isinstance(previous, dict) and "expr" in previous):
                fields[name] = value
    return fields


def editable_spec(
    model: type[BaseModel],
    seeds: Mapping[str, JsonValue],
) -> type[BaseModel]:
    """Derive the input subclass of a persistent Spec and its nested models.

    seeds marks Expr initial values, whose fields lose static defaults.
    QickParam alternatives are removed. FieldMeta becomes Display metadata.
    A str-or-model child becomes a tagged union of a library reference and the
    model, so draft paths equal the Spec's field paths.
    Module metadata is omitted from input, descriptions and writes.
    Validating the projected data as the Spec uses the empty metadata default.
    The Spec's validators are inherited; the Spec class is not modified.
    """
    annotations: dict[str, object] = {}
    namespace: dict[str, object] = {
        "__module__": __name__,
        "__annotations__": annotations,
    }
    for name, info in model.model_fields.items():
        if unsupported_module_field(name, info):
            # A ClassVar annotation removes the inherited Pydantic field.
            annotations[name] = ClassVar[None]
            continue
        seed = seeds.get(name)
        fields = (
            seed
            if isinstance(seed, dict)
            else _list_seed_fields(seed)
            if isinstance(seed, list)
            else {}
        )
        annotations[name] = _editable(info.annotation, fields)
        derived = deepcopy(info)
        if (ref := ref_type(annotations[name])) is not None:
            derived.discriminator = ref.tag
        if isinstance(seed, dict) and "expr" in seed:
            derived.default = PydanticUndefined
            derived.default_factory = None
        display = _spec_display(name, info)
        if isinstance(seed, dict) and seed.get("hidden") is True:
            if "value" in seed:
                derived.default = seed["value"]
                derived.default_factory = None
                derived.validate_default = True
            display = (display or Display()).overlay(Display(hidden=True))
        if display is not None:
            derived.metadata.append(display)
        namespace[name] = derived

    def options(
        cls: type[FormModel], env: FormEnv
    ) -> Mapping[FormPath, tuple[Option, ...]]:
        return {
            (name,): reference_options(info.annotation, env)
            for name, info in cls.model_fields.items()
            if ref_type(info.annotation) is not None
        }

    def defaults(cls: type[FormModel], env: FormEnv) -> dict[str, JsonValue]:
        del env
        return supported_input(cls, complete_input(cls, {}))

    namespace["converters"] = classmethod(model_converters)
    namespace["options"] = classmethod(options)
    namespace["defaults"] = classmethod(defaults)
    bases = (model,) if issubclass(model, FormModel) else (FormModel, model)
    result = new_class(
        f"{model.__name__}Input", bases, exec_body=lambda ns: ns.update(namespace)
    )
    if not issubclass(result, BaseModel):
        raise TypeError("Editable Spec must be a Pydantic model")
    return result


def _template_subtree(
    data: dict[str, JsonValue], ancestry: tuple[tuple[str, str, str], ...]
) -> dict[str, JsonValue] | None:
    """Select an authored position only when every persistent branch tag matches.

    The input is persistent JSON: a child key ends the path.
    """
    for name, tag, value in ancestry:
        if name:
            child = data.get(name)
            if not isinstance(child, dict):
                return None
            data = child
        if data.get(tag) != value:
            return None
    return data


def bind_template_defaults(
    models: tuple[type[BaseModel], ...],
    template: Template,
    catalog: Mapping[str, TemplateDef],
) -> None:
    """Bind existing defaults on this template's dedicated generated model tree.

    Each branch uses fresh template input only at the same relative path and
    matching ancestry tags; other branches use their static type defaults.
    Models must be freshly derived input types, never shared persistent Specs.
    The existing template resolver owns Slot presence and captured-source errors.
    """

    def bind(
        model: type[BaseModel], ancestry: tuple[tuple[str, str, str], ...]
    ) -> None:
        if not issubclass(model, FormModel):
            raise TypeError("Template defaults require generated FormModel types")

        def defaults(cls: type[FormModel], env: FormEnv) -> dict[str, JsonValue]:
            data = template_input(template, catalog, models, env)
            subtree = _template_subtree(data, ancestry)
            if subtree is None:
                return static_defaults(cls)
            return supported_input(cls, complete_input(cls, subtree))

        # Install the descriptor, not a bound method; typed assignment expects the latter.
        type.__setattr__(model, "defaults", classmethod(defaults))
        for name, info in model.model_fields.items():
            for child in _editable_kinds(info.annotation):
                tag, value = _spec_tag(child)
                bind(child, (*ancestry, (name, tag, value)))

    for model in models:
        tag, value = _spec_tag(model)
        bind(model, (("", tag, value),))


class ModuleField:
    """A core module field: a library reference or editable contents, and lowering.

    annotation is the generated field type, including None when nullable.
    """

    def __init__(
        self,
        annotation: object,
        path: tuple[str, ...],
        node: Slot | Template | None,
        *,
        specs: tuple[type[ConfigBase], ...] | None = None,
        ref_specs: tuple[type[ConfigBase], ...] | None = None,
    ) -> None:
        self.specs = module_specs(annotation) if specs is None else specs
        self.ref_specs = self.specs if ref_specs is None else ref_specs
        self.path = path
        self.node = node
        # List positions share visibility, never another position's literal/source.
        self.shared_hidden_paths: frozenset[str] = frozenset()
        self.nullable = type(None) in members(annotation)
        self.catalog: Mapping[str, TemplateDef] = {}
        self.waveform = set(self.specs) <= set(members(WaveformSpec))
        self.tag = _spec_tag(self.specs[0])[0]
        self.native = bool(
            model_members(annotation, NativeModuleBase)
            or model_members(annotation, NativeWaveformBase)
        )
        self._generate({})

    def _generate(self, seeds: Mapping[str, JsonValue]) -> None:
        """Build the editable models and field type for authored Hidden and Expr seeds."""
        self.editable = tuple(editable_spec(spec, seeds) for spec in self.specs)
        field = _reference_or(self.editable, self.ref_specs, checked=True)
        self.annotation = union_type((field, type(None))) if self.nullable else field

    def bind(self, catalog: Mapping[str, TemplateDef]) -> None:
        """Validate the node against catalog and regenerate annotation for it."""
        node = self.node
        seeds: dict[str, JsonValue] = {}
        if isinstance(node, Template):
            template_input(node, catalog, self.editable, None)
            seeds = template_seed_tree(node, catalog)
        elif node is not None:
            for path, value in node.set.items():
                set_path(seeds, path, declaration_seed(value))
        for path in self.shared_hidden_paths:
            set_path(seeds, path, {"hidden": True})
        self._generate(seeds)
        if isinstance(node, Template):
            bind_template_defaults(self.editable, node, catalog)
        self.catalog = catalog

    def initial_input(self, env: FormEnv) -> dict[str, JsonValue] | None:
        """Build fresh input from the Slot or Template; an unresolved Slot gives None."""
        node = self.node
        if isinstance(node, Template):
            return self.project(template_input(node, self.catalog, self.editable, env))
        if node is None:
            return None
        ref = ref_type(self.annotation)
        key = slot_key(node, env, waveform=self.waveform)
        if key is None or ref is None:
            return None
        spec = ref.read(key, env)
        model = spec_model(self.annotation, spec)
        if model is None:
            raise IncompatibleSlotFamilyError(node.path)
        if not node.copy:
            return ref.draft(key)
        data = persistent_input(model, spec_input(model, spec))
        for path, value in node.set.items():
            set_slot_path(model, data, path, scalar_seed(value), env)
        return self.project(complete_input(model, complete_input(type(spec), data)))

    def project(self, data: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """Turn persistent or native module JSON into this field's inline draft.

        Unsupported fields are omitted and child key strings become references.
        No sources, defaults, converters or materialization run.
        """
        return supported_input(selected_model(self.annotation, data), data)

    def materialize(self, item: BaseModel, env: FormEnv) -> ConfigBase:
        """Resolve this field's validated value into the cfg family it declares."""
        raw = (
            item.name
            if isinstance(item, LibraryRef)
            else persistent_input(type(item), item.model_dump(mode="json"))
        )
        context = env.library.validation_context() if env.library is not None else None
        if self.waveform:
            waveform = WaveformCfgFactory.from_raw(raw, context=context)
            return (
                NativeWaveformFactory.from_core(waveform, context=context)
                if self.native
                else waveform
            )
        cfg = ModuleCfgFactory.from_raw(raw, context=context)
        return (
            NativeModuleFactory.from_core(cfg, context=context) if self.native else cfg
        )
