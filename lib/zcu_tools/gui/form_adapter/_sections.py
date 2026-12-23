"""Generate recursive cfg sections, their defaults and native value projections."""

from collections.abc import Mapping
from copy import deepcopy
from functools import partial
from types import new_class
from typing import Annotated, get_args, get_origin

from pydantic import BaseModel, Field, JsonValue, ValidationError
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined, PydanticUndefinedType

from zcu_tools.cfg_model import (
    CfgInputValue,
    ConfigBase,
    Expr,
    FieldMeta,
    FormNode,
    Hidden,
    LogPoints,
    ModuleSpec,
    Range,
    Slot,
    Template,
    TemplateDef,
    WaveformSpec,
    get_field_meta,
)
from zcu_tools.gui.form import (
    Display,
    FormEnv,
    FormModel,
    FormPath,
    FormWritePath,
    InputConverter,
    Option,
    static_defaults,
)
from zcu_tools.program.v2.sweep import LogSweepCfg, RangeCfg, SweepCfg

from ._converters import model_converters
from ._display import field_display
from ._modules import (
    ModuleField,
    editable_spec,
    module_specs,
)
from ._seeds import (
    disabled_model_defaults,
    persistent_input,
    selected_model,
)
from ._types import (
    annotated_type,
    branch_metadata,
    branch_tag,
    replace_models,
    union_type,
)
from ._types import members as _members
from .device_name import device_suggestions
from .fixed_elements import FixedElementsForm
from .log_points import (
    ExplicitIntegerPoints,
    IntegerPointsInput,
    LogIntegerPoints,
    PositiveExplicitIntegerPoints,
    PositiveIntegerPointsInput,
    PositiveLogIntegerPoints,
)
from .sweep import CenterSpan, LinRange, StepCenter, StepRange, sweep_converter


def _sweep_branch(
    base: type[FormModel], node: FormNode, decimals: int | None, unit: str | None
) -> type[FormModel]:
    """Specialize authored endpoint requirements and float display precision."""
    fields: dict[str, FieldInfo] = {}
    for name, info in base.model_fields.items():
        if info.annotation is not float:
            continue
        required = (
            isinstance(node, Range)
            and name in ("start", "stop")
            and (getattr(node, name) is None or isinstance(getattr(node, name), Expr))
        )
        if not required and decimals is None and unit is None:
            continue
        endpoint = deepcopy(info)
        if required:
            endpoint.default = PydanticUndefined
            endpoint.default_factory = None
        if decimals is not None:
            endpoint.metadata.append(Display(decimals=decimals))
        if unit is not None:
            endpoint.metadata.append(Display(unit=unit))
        fields[name] = endpoint
    model = new_class(
        f"Authored{base.__name__}",
        (base,),
        exec_body=lambda ns: ns.update(
            {
                "__module__": "zcu_tools.gui.form_adapter.form",
                "__annotations__": {name: float for name in fields},
                **fields,
            }
        ),
    )
    if not issubclass(model, FormModel):
        raise TypeError("Generated sweep model must implement FormModel")
    return model


def _sweep_model(node: FormNode, info: FieldInfo) -> object:
    """Build four active branches; Expr and None endpoints lose inherited defaults.

    node is the authored sweep; info is its core field declaration. Float
    precision and units apply to all coordinates and step, never n.
    No expression is evaluated and no shared branch class is modified.
    """
    meta = get_field_meta(info)
    decimals = meta.decimals if meta is not None else None
    branches = tuple(
        _sweep_branch(base, node, decimals, meta.unit if meta is not None else None)
        for base in (LinRange, CenterSpan, StepRange, StepCenter)
    )
    annotation: object = Annotated[
        union_type(branches), Field(discriminator="kind"), sweep_converter(branches)
    ]
    for item in branch_metadata(info.annotation, SweepCfg):
        annotation = annotated_type(annotation, item)
    return (
        union_type((annotation, type(None)))
        if type(None) in _members(info.annotation)
        else annotation
    )


def _section_type(annotation: object) -> type[BaseModel] | None:
    members = tuple(
        member for member in _members(annotation) if member is not type(None)
    )
    if (
        len(members) == 1
        and isinstance(model := members[0], type)
        and issubclass(model, BaseModel)
        and not issubclass(model, SweepCfg)
    ):
        return model
    return None


def _seed_json(seed: FormNode) -> JsonValue:
    if isinstance(seed, list):
        return [_seed_json(item) for item in seed]
    if isinstance(seed, Expr):
        return {"expr": seed.text}
    if isinstance(seed, complex):
        return {"__complex__": [seed.real, seed.imag]}
    if seed is None or isinstance(seed, (str, int, float, bool)):
        return seed
    raise TypeError(f"Not a scalar form seed: {seed!r}")


def _check_position_seed(node: FormNode, path: FormWritePath) -> None:
    """Position trees supply values, never alter the shared element declaration."""
    if isinstance(node, Hidden):
        raise ValueError(
            f"{path!r}: position seed cannot change the shared element declaration "
            f"with {type(node).__name__}; declare shared constraints on the element type"
        )
    if isinstance(node, Mapping):
        for name, child in node.items():
            _check_position_seed(child, (*path, name))
    elif isinstance(node, list):
        for index, child in enumerate(node):
            _check_position_seed(child, (*path, index))


def _field_info(info: FieldInfo, *, endpoint_display: Display | None) -> FieldInfo:
    result = deepcopy(info)
    suggestions = device_suggestions(info)
    if suggestions is not None:
        result.metadata.append(suggestions)
    display = field_display(info)
    if SweepCfg in _members(info.annotation):
        display = (display or Display()).overlay(Display(decimals=None, selector=False))
    elif (
        display is not None
        and display.decimals is not None
        and _section_type(info.annotation) in (RangeCfg, LogSweepCfg)
    ):
        display = display.overlay(Display(decimals=None))
    elif endpoint_display is not None and info.annotation is float:
        display = (display or Display()).overlay(endpoint_display)
    if display is not None:
        result.metadata.append(display)
    return result


PERSISTENT_SPECS = frozenset(
    model
    for model in (*_members(ModuleSpec), *_members(WaveformSpec))
    if isinstance(model, type)
)


class SpecSection:
    """A persistent module or waveform Spec root converts input back to that Spec.

    The generated model subclasses both FormModel and the Spec's input model, so
    hosts use it as a FormState root or as a ModuleInline module field. Child
    library keys use tagged inputs and lower back to strings; nothing is
    looked up or materialized.
    spec is a concrete persistent ConfigBase type; tree must be empty or
    construction raises ValueError. editable is its input projection; model is
    the generated root class. children and modules are empty mappings, exposing
    the same traversal interface as Section. No sources are read at construction.
    """

    def __init__(self, spec: type[ConfigBase], tree: Mapping[str, FormNode]) -> None:
        if tree:
            raise ValueError(f"{spec.__name__}: Spec forms take no authored tree")
        self.editable = editable_spec(spec, {})
        model = new_class(
            f"{spec.__name__}Form",
            (self.editable,),
            exec_body=lambda ns: ns.update(
                {"__module__": "zcu_tools.gui.form_adapter.form"}
            ),
        )
        if not issubclass(model, FormModel):
            raise TypeError("Generated Spec model must implement FormModel")
        self.model: type[FormModel] = model
        self.children: dict[str, Section] = {}
        self.modules: dict[str, ModuleField] = {}

    def seed_origins(self, prefix: FormWritePath = ()) -> dict[FormWritePath, str]:
        """Return no authored source origins for an empty persistent-Spec tree."""
        del prefix
        return {}

    def template_metadata(self) -> dict[FormWritePath, FieldMeta]:
        """Return no template metadata for an empty persistent-Spec tree."""
        return {}

    def bind_templates(self, catalog: Mapping[str, TemplateDef], adapter: str) -> None:
        """Accept the host catalog and adapter name; Spec roots have no seed nodes."""
        # The section contains no Template or Slot node to resolve.
        del catalog, adapter

    def to_raw(
        self, value: BaseModel, env: FormEnv, errors: dict[tuple[str | int, ...], str]
    ) -> dict[str, CfgInputValue]:
        """Project a validated model back to Spec fields, preserving child keys.

        env and errors follow Section.to_raw but remain unused: Spec projection
        neither reads sources nor materializes native modules.
        """
        del env, errors
        return {
            name: item
            for name, item in persistent_input(
                type(value), value.model_dump(mode="json")
            ).items()
        }


def _section_converters(
    fields: Mapping[str, ModuleField],
    core: type[BaseModel],
    _cls: type[FormModel],
    env: FormEnv,
) -> Mapping[tuple[str | int, ...], InputConverter]:
    converters = model_converters(_cls, env) | {
        (name,): field.converter(env) for name, field in fields.items()
    }
    if issubclass(core, FormModel):
        converters.update(core.converters(env))
    return converters


def _core_field_names(core: type[BaseModel], field_order: tuple[str, ...]) -> list[str]:
    """Keep the declared core order, then promote field_order stably."""
    return [
        *field_order,
        *(name for name in core.model_fields if name not in field_order),
    ]


class Section:
    """Generate a recursive input section from a native model and authored tree.

    core supplies field annotations; tree supplies seeds and declaration nodes;
    path is the enclosing model-field path for diagnostics. endpoint_display is
    overlaid on the two endpoints of a nested RangeCfg or LogSweepCfg. Unknown fields,
    unsupported declarations and position-specific list constraints raise at
    construction without reading sources.

    model is the generated FormModel class. core, tree and path retain those
    declarations. children maps ordinary model fields to sections; lists maps
    model-list fields to their shared element section. element_seeds maps list
    fields to per-position initial-value sections. branches maps native tagged
    union fields to their generated branch sections. modules maps module fields
    to their conversion declarations. These mappings remain owned here.
    """

    def __init__(
        self,
        core: type[BaseModel],
        tree: Mapping[str, FormNode],
        path: tuple[str, ...],
        *,
        field_order: tuple[str, ...] = (),
        endpoint_display: Display | None = None,
    ) -> None:
        unknown = tree.keys() - core.model_fields.keys()
        if unknown:
            raise ValueError(
                f"{'.'.join(path) or core.__name__}: unknown fields {sorted(unknown)}"
            )
        self.core = core
        self.tree = dict(tree)
        self.path = path
        self.children: dict[str, Section] = {}
        self.lists: dict[str, Section] = {}
        self.branches: dict[str, tuple[Section, ...]] = {}
        self.element_seeds: dict[str, tuple[Section, ...]] = {}
        self.modules: dict[str, ModuleField] = {}
        namespace: dict[str, object] = {"__module__": "zcu_tools.gui.form_adapter.form"}
        annotations: dict[str, object] = {}
        for name in _core_field_names(core, field_order):
            info = core.model_fields[name]
            node = tree.get(name)
            if isinstance(node, Hidden):
                if info.is_required() and node.value is PydanticUndefined:
                    raise ValueError(
                        f"{'.'.join((*path, name))}: Hidden requires a core default"
                    )
                continue
            annotation = self._annotation(name, info, node)
            field_info = _field_info(info, endpoint_display=endpoint_display)
            if isinstance(node, LogPoints):
                # Native list constraints apply after lowering, not to the input model.
                field_info.metadata = [
                    item for item in field_info.metadata if isinstance(item, Display)
                ]
            if (
                name in self.modules
                or SweepCfg in _members(info.annotation)
                or isinstance(node, LogPoints)
            ):
                field_info.discriminator = "kind"
            if isinstance(node, Expr):
                field_info.default = PydanticUndefined
                field_info.default_factory = None
            annotations[name] = annotation
            namespace[name] = field_info
        section = self

        def defaults(cls: type[FormModel], env: FormEnv) -> dict[str, JsonValue]:
            del cls
            return section.default_data(env)

        def options(
            _cls: type[FormModel], env: FormEnv
        ) -> Mapping[tuple[str | int, ...], tuple[Option, ...]]:
            result: dict[tuple[str | int, ...], tuple[Option, ...]] = {
                (name,): field.options(env) for name, field in section.modules.items()
            }
            result.update(
                {
                    (name,): (
                        Option(
                            "Log",
                            {"kind": "log"},
                            fields=LogIntegerPoints
                            if node.include_zero
                            else PositiveLogIntegerPoints,
                        ),
                        Option(
                            "List",
                            {"kind": "list"},
                            fields=ExplicitIntegerPoints
                            if node.include_zero
                            else PositiveExplicitIntegerPoints,
                        ),
                    )
                    for name, node in section.tree.items()
                    if isinstance(node, LogPoints)
                }
            )
            return result

        namespace.update(
            converters=classmethod(partial(_section_converters, section.modules, core)),
            __annotations__=annotations,
            defaults=classmethod(defaults),
            options=classmethod(options),
        )
        model = new_class(
            f"{core.__name__}Form",
            (FixedElementsForm,),
            exec_body=lambda ns: ns.update(namespace),
        )
        if not issubclass(model, FormModel):
            raise TypeError("Generated model must implement FormModel")
        self.model = model

    def _annotation(self, name: str, info: FieldInfo, node: FormNode) -> object:
        if isinstance(node, Expr):
            for annotation in _members(info.annotation):
                if (get_origin(annotation) or annotation) in (dict, Mapping):
                    raise TypeError(
                        f"{'.'.join((*self.path, name))}: whole mapping Expr is "
                        f"unsupported for {annotation!r}; use a core default or literal input"
                    )
        if isinstance(node, LogPoints):
            if get_origin(info.annotation) is not list or _members(
                get_args(info.annotation)[0]
            ) != (int,):
                raise TypeError(f"{(*self.path, name)!r}: LogPoints requires list[int]")
            return (
                IntegerPointsInput if node.include_zero else PositiveIntegerPointsInput
            )
        if module_specs(info.annotation):
            field = ModuleField(
                info.annotation,
                (*self.path, name),
                node if isinstance(node, (Slot, Template)) else None,
            )
            self.modules[name] = field
            return (
                union_type((field.annotation, type(None)))
                if type(None) in _members(info.annotation)
                else field.annotation
            )
        if SweepCfg in _members(info.annotation):
            return _sweep_model(node, info)
        if get_origin(info.annotation) is list:
            element_type = get_args(info.annotation)[0]
            if isinstance(element_type, type) and issubclass(element_type, ConfigBase):
                return self._model_list_annotation(name, element_type, node)
        child_core = _section_type(info.annotation)
        if child_core is None:
            return self._tagged_annotation(name, info)
        child = self._child_section(child_core, name, info, node)
        self.children[name] = child
        return (
            child.model | None
            if type(None) in _members(info.annotation)
            else child.model
        )

    def _child_section(
        self, core: type[BaseModel], name: str, info: FieldInfo, node: FormNode
    ) -> "Section":
        """Project a nested section; ranges pass display hints to their endpoints.

        RangeCfg passes decimals. LogSweepCfg also passes the unit, like SweepCfg.
        A Range seeds LogSweepCfg; an endpoint of None stays blank and required.
        """
        tree: Mapping[str, FormNode] = node if isinstance(node, Mapping) else {}
        if core is LogSweepCfg and isinstance(node, Range):
            seeds = {"start": node.start, "stop": node.stop, "expts": node.expts}
            tree = {key: seed for key, seed in seeds.items() if seed is not None}
        meta = get_field_meta(info)
        endpoint_display = None
        if meta is not None and core is RangeCfg:
            endpoint_display = Display(decimals=meta.decimals)
        elif meta is not None and core is LogSweepCfg:
            endpoint_display = Display(decimals=meta.decimals, unit=meta.unit)
        return Section(
            core, tree, (*self.path, name), endpoint_display=endpoint_display
        )

    def _tagged_annotation(self, name: str, info: FieldInfo) -> object:
        """Project native tagged branches without replacing handwritten FormModels."""
        members = _members(info.annotation)
        models = tuple(
            member
            for member in members
            if isinstance(member, type)
            and issubclass(member, BaseModel)
            and not issubclass(member, FormModel)
        )
        if (
            len(models) < 2
            or len(models) != len(members) - (type(None) in members)
            or branch_tag(models) is None
        ):
            return info.annotation
        branches = tuple(Section(model, {}, (*self.path, name)) for model in models)
        self.branches[name] = branches
        return replace_models(
            info.annotation, {branch.core: branch.model for branch in branches}
        )

    def _model_list_annotation(
        self, name: str, element_type: type[ConfigBase], node: FormNode
    ) -> object:
        """Build the runtime list annotation for the native model field ``name``.

        ``element_type`` is the ConfigBase subclass shared by all elements.
        ``node`` is None or a list of per-position mapping trees. Register the
        shared child in ``self.lists`` before validating position trees, then
        register their Sections in ``self.element_seeds`` when node is supplied.
        Position values never change the shared element declaration.

        Return list[child.model] as a runtime annotation. Reject malformed trees
        with TypeError and declaration-changing position seeds with ValueError;
        indexed rejection paths and child Section errors propagate unchanged.
        """
        child = Section(element_type, {}, (*self.path, name))
        self.lists[name] = child
        if node is not None:
            if not isinstance(node, list) or any(
                not isinstance(item, Mapping) for item in node
            ):
                raise TypeError(
                    f"{(*self.path, name)!r}: expected a list of element trees"
                )
            for index, item in enumerate(node):
                _check_position_seed(item, (*self.path, name, index))
            self.element_seeds[name] = tuple(
                Section(element_type, item, (*self.path, name))
                for item in node
                if isinstance(item, Mapping)
            )
        return list[child.model]

    def seed_origins(self, prefix: FormWritePath = ()) -> dict[FormWritePath, str]:
        """Return authored Slot paths and Template IDs as source ancestry."""
        result: dict[FormWritePath, str] = {}
        for name, module in self.modules.items():
            node = module.node
            if isinstance(node, Slot):
                result[(*prefix, name)] = node.path
            elif isinstance(node, Template):
                result[(*prefix, name)] = f"template:{node.id}"
        for name, child in self.children.items():
            result.update(child.seed_origins((*prefix, name)))
        for name, positions in self.element_seeds.items():
            for index, child in enumerate(positions):
                result.update(child.seed_origins((*prefix, name, index)))
        return result

    def template_metadata(self) -> dict[FormWritePath, FieldMeta]:
        """Collect root-relative metadata from Templates authored in the tree."""
        result: dict[FormWritePath, FieldMeta] = {}
        for module in self.modules.values():
            node = module.node
            if isinstance(node, Template):
                result.update(node.seed_metadata)
        for child in self.children.values():
            result.update(child.template_metadata())
        for positions in self.element_seeds.values():
            for child in positions:
                result.update(child.template_metadata())
        return result

    def _sweep_defaults(self) -> dict[str, JsonValue]:
        """Select Range + Expts for fresh, otherwise unauthored sweep fields."""
        return {
            name: {"kind": "linrange"}
            for name, info in self.core.model_fields.items()
            if name in self.model.model_fields
            and SweepCfg in _members(info.annotation)
            and not (info.default is None and name not in self.tree)
        }

    def _native_branches(self, data: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """Project serialized native defaults through their declared active branch."""
        result: dict[str, JsonValue] = {}
        for name, branches in self.branches.items():
            item = data.get(name)
            if isinstance(item, dict):
                model = selected_model(self.core.model_fields[name].annotation, item)
                branch = next(branch for branch in branches if branch.core is model)
                result[name] = branch.native_data(item)
        return result

    def _native_defaults(self, data: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        result = self._native_branches(data)
        for name, field in self.modules.items():
            native = data.get(name)
            if isinstance(native, dict):
                result[name] = field.native_input(native)
        for name, child in self.lists.items():
            native = data.get(name)
            if isinstance(native, list):
                result[name] = [
                    child.native_data(item) if isinstance(item, dict) else item
                    for item in native
                ]
        return result

    def default_data(self, env: FormEnv) -> dict[str, JsonValue]:
        """Build fresh raw defaults from seeds and captured env, without mutation.

        Missing aliases remain absent. Module/template source failures propagate;
        expression seeds remain raw for Core default evaluation.
        """
        data = {**self._sweep_defaults(), **static_defaults(self.model)}
        data.update(self._native_defaults(data))
        for name, node in self.tree.items():
            if isinstance(node, Hidden):
                continue
            if name in self.element_seeds:
                data[name] = [
                    child.default_data(env) for child in self.element_seeds[name]
                ]
            elif node is None and type(None) in _members(
                self.core.model_fields[name].annotation
            ):
                data[name] = None
            elif name in self.children:
                data[name] = self.children[name].default_data(env)
            elif name in self.modules:
                data.pop(name, None)
                if (module := self.modules[name].initial_input(env)) is not None:
                    data[name] = module
            elif isinstance(node, LogPoints):
                data[name] = {"kind": "log", "max": node.max, "points": node.points}
            elif isinstance(node, Range):
                data[name] = {
                    "kind": "linrange",
                    "start": _seed_json(node.start),
                    "stop": _seed_json(node.stop),
                    "n": node.expts,
                }
            else:
                data[name] = _seed_json(node)
        # Disabled selectors need explicit null; existing authored values win.
        data = (
            disabled_model_defaults(self.model)
            | {
                name: None
                for name in self.modules
                if self.core.model_fields[name].default is None
            }
            | data
        )
        data.update(self._required_children(data, env))
        return data

    def _required_children(
        self, data: Mapping[str, JsonValue], env: FormEnv
    ) -> dict[str, JsonValue]:
        return {
            name: child.default_data(env)
            for name, child in self.children.items()
            if name not in data and self.core.model_fields[name].is_required()
        }

    def native_data(self, data: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """Project a native element default recursively, without reading sources."""
        result = dict(data)
        result.update(self._native_branches(data))
        for name, field in self.modules.items():
            item = result.get(name)
            if isinstance(item, dict):
                result[name] = field.native_input(item)
        for name, child in self.children.items():
            item = result.get(name)
            if isinstance(item, dict):
                result[name] = child.native_data(item)
        for name, child in self.lists.items():
            items = result.get(name)
            if isinstance(items, list):
                result[name] = [
                    child.native_data(item) if isinstance(item, dict) else item
                    for item in items
                ]
        for name, info in self.core.model_fields.items():
            item = result.get(name)
            if SweepCfg in _members(info.annotation) and isinstance(item, dict):
                result[name] = {
                    "kind": "linrange",
                    "start": item.get("start"),
                    "stop": item.get("stop"),
                    "n": item.get("expts"),
                }
        return result

    def _module_hidden_paths(self) -> dict[tuple[str, ...], frozenset[str] | None]:
        """Collect visibility; explicit nullable None declares no module policy."""
        paths: dict[tuple[str, ...], frozenset[str] | None] = {}
        for name, field in self.modules.items():
            node = field.node
            if field.nullable and self.tree.get(name, PydanticUndefined) is None:
                paths[(name,)] = None
            else:
                paths[(name,)] = (
                    frozenset(
                        path
                        for path, seed in node.set.items()
                        if isinstance(seed, Hidden)
                    )
                    if node is not None
                    else frozenset()
                )
        for name, child in self.children.items():
            paths.update(
                {
                    (name, *path): hidden
                    for path, hidden in child._module_hidden_paths().items()
                }
            )
        return paths

    def _share_hidden_paths(self, positions: tuple["Section", ...]) -> None:
        """Install a homogeneous list policy; position defaults remain independent."""
        if not positions:
            return
        policies = [position._module_hidden_paths() for position in positions]
        for path in policies[0]:
            declarations = [
                (index, hidden)
                for index, policy in enumerate(policies)
                if (hidden := policy[path]) is not None
            ]
            hidden = frozenset[str]()
            if declarations:
                first_index, hidden = declarations[0]
                for index, other in declarations[1:]:
                    if other != hidden:
                        raise ValueError(
                            f"{self.path!r}: Hidden paths must match at every list position; "
                            f"positions {first_index} and {index} differ"
                        )
            section = self
            for name in path[:-1]:
                section = section.children[name]
            section.modules[path[-1]].shared_hidden_paths = hidden

    def bind_templates(self, catalog: Mapping[str, TemplateDef], adapter: str) -> None:
        """Validate and bind a detached catalog recursively, then rebuild model.

        adapter names the host definition in ValueError diagnostics. Unknown
        templates or malformed seeds raise before the section can be published.
        """
        for field in self.modules.values():
            try:
                field.validate_templates(catalog)
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"Adapter {adapter!r}, {'.'.join(field.path)}: {exc}"
                ) from exc
        for name, child in self.lists.items():
            child._share_hidden_paths(self.element_seeds.get(name, ()))
        for child in (
            *self.children.values(),
            *self.lists.values(),
            *(branch for branches in self.branches.values() for branch in branches),
        ):
            child.bind_templates(catalog, adapter)
        for seeds in self.element_seeds.values():
            for seed in seeds:
                seed.bind_templates(catalog, adapter)
        for field in self.modules.values():
            field.catalog = catalog
        self.model.model_rebuild(force=True)

    def _list_raw(
        self,
        value: BaseModel,
        env: FormEnv,
        errors: dict[FormWritePath, str],
        prefix: FormWritePath,
    ) -> dict[str, CfgInputValue]:
        raw: dict[str, CfgInputValue] = {}
        for name, child in self.lists.items():
            items: object = getattr(value, name)
            if not isinstance(items, list) or any(
                not isinstance(item, BaseModel) for item in items
            ):
                raise TypeError(
                    f"{(*prefix, name)!r}: expected validated model elements"
                )
            raw[name] = [
                child.to_raw(item, env, errors, (*prefix, name, index))
                for index, item in enumerate(items)
            ]
        for name, node in self.tree.items():
            if isinstance(node, LogPoints):
                item = getattr(value, name)
                if not isinstance(item, LogIntegerPoints | ExplicitIntegerPoints):
                    raise TypeError(
                        f"{(*prefix, name)!r}: expected validated integer points"
                    )
                raw[name] = item.values
        return raw

    def _branch_raw(
        self,
        value: BaseModel,
        env: FormEnv,
        errors: dict[FormWritePath, str],
        prefix: FormWritePath,
    ) -> dict[str, CfgInputValue]:
        """Lower only the validated active branch of each generated native union."""
        raw: dict[str, CfgInputValue] = {}
        for name, branches in self.branches.items():
            item: object = getattr(value, name)
            for branch in branches:
                if isinstance(item, branch.model):
                    raw[name] = branch.to_raw(item, env, errors, (*prefix, name))
                    break
        return raw

    def preserves_field_path(self, path: FormPath) -> bool:
        """Whether a native diagnostic path addresses the same generated field.

        Ordinary model fields and model-list indexes preserve their paths.
        An unchanged JSON container owns the errors below it. Locations in
        derived representations are not addresses into the draft.
        """
        if (
            not path
            or not isinstance(name := path[0], str)
            or name not in self.model.model_fields
        ):
            return False
        if any(
            field.validation_alias is not None
            for field in self.core.model_fields.values()
        ):
            return False
        if name in self.children:
            return self.children[name].preserves_field_path(path[1:])
        if name in self.lists:
            return (
                len(path) > 2
                and isinstance(path[1], int)
                and self.lists[name].preserves_field_path(path[2:])
            )
        annotation = self.core.model_fields[name].annotation
        if self.model.model_fields[name].annotation != annotation:
            return False
        members = tuple(
            member for member in _members(annotation) if member is not type(None)
        )
        return len(path) == 1 or (
            len(members) == 1 and get_origin(members[0]) in (list, tuple, dict, Mapping)
        )

    def to_raw(
        self,
        value: BaseModel,
        env: FormEnv,
        errors: dict[tuple[str | int, ...], str],
        path: FormWritePath | None = None,
    ) -> dict[str, CfgInputValue]:
        """Project a validated generated value into native cfg constructor data.

        env supplies captured module sources. Conversion errors accumulate in
        errors at indexed field paths; callers must reject a nonempty mapping.
        path overrides the declaration path during list-element traversal.
        Sources and value are not mutated; unrelated provider failures propagate.
        """
        prefix = self.path if path is None else path
        raw: dict[str, CfgInputValue] = value.model_dump(mode="python")
        raw.update(
            {
                name: node.value
                for name, node in self.tree.items()
                if isinstance(node, Hidden)
                and not isinstance(node.value, PydanticUndefinedType)
            }
        )
        raw.update(self._list_raw(value, env, errors, prefix))
        for name, child in self.children.items():
            item: object = getattr(value, name)
            if isinstance(item, BaseModel):
                raw[name] = child.to_raw(item, env, errors, (*prefix, name))
        raw.update(self._branch_raw(value, env, errors, prefix))
        for name, field in self.modules.items():
            item: object = getattr(value, name)
            if item is None:
                raw.pop(name, None)
            elif isinstance(item, BaseModel):
                try:
                    raw[name] = field.materialize(item, env)
                except (ValueError, TypeError) as exc:
                    errors[(*prefix, name)] = str(exc)
        for name, info in self.core.model_fields.items():
            if name not in value.__class__.model_fields:
                continue
            item: object = getattr(value, name)
            if SweepCfg in _members(info.annotation) and isinstance(
                item, LinRange | CenterSpan | StepRange | StepCenter
            ):
                try:
                    sweep = SweepCfg(
                        start=item.start,
                        stop=item.stop,
                        expts=item.n,
                        step=item.step
                        if isinstance(item, StepRange | StepCenter)
                        else (item.stop - item.start) / (item.n - 1)
                        if item.n > 1
                        else 0,
                    )
                except ValidationError as exc:
                    errors[(*prefix, name)] = str(exc)
                else:
                    raw[name] = sweep.model_dump(mode="json")
        return raw
