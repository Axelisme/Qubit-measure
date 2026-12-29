"""Generate Qt-free form models and validated adapter-owned inputs."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from types import MappingProxyType, new_class

from pydantic import JsonValue, ValidationError

from zcu_tools.cfg_model import (
    ConfigBase,
    FormNode,
    Template,
    TemplateDef,
)
from zcu_tools.gui.form import (
    FormEnv,
    FormErrors,
    FormInput,
    FormModel,
    FormPreview,
    FormState,
    preview_tree,
)

from ._modules import (
    bind_template_defaults,
    editable_spec,
)
from ._sections import PERSISTENT_SPECS, Section, SpecSection
from ._seeds import persistent_input, spec_input, template_seed_tree
from ._seeds import template_input as _template_input
from .fixed_elements import FixedElements, FixedElementsForm


class Form[C: ConfigBase]:
    """Generate a form model from an input type and its authored starting tree.

    core_cfg is the validated output type, which may differ from experiment cfg.
    tree keys follow its nested field names. Unspecified fields derive shape and defaults from core declarations.
    Hidden(value) omits input and supplies a core-validated literal at conversion.
    Hidden() requires a core default; unknown keys fail with ValueError at creation.
    model is a generated FormModel class, used only through the public form API.
    initial_values optionally takes (env, defaults), where env is the fixed
    FormEnv and defaults is the fresh dict from model.defaults(env), before
    expression evaluation. It returns the complete initial input (JSON in this
    Form's public input schema, not native cfgs or FormNodes). It may modify
    defaults in place and return it, or return a new tree.
    default_input builds declared defaults once, calls the factory once and
    deep-copies its complete return value without merging declared defaults.
    Unknown root fields raise ValueError. The factory must
    not mutate or refresh the env; its source errors propagate. Returned values
    use the normal seed, expression, source and fixed-element admission paths;
    invalid field values remain invalid input, not numeric fallbacks. It cannot
    change field shape, requiredness, hidden policy or generated declarations.
    For example, Form(Cfg, {}, initial_values=lambda env, defaults: {**defaults, "count": 5})
    seeds a declared count field while retaining the other defaults.
    default_input checks seeds against the supplied captured FormEnv. Measure
    replaces the capture on Refresh or Reset (ADR-0065). The host calls
    bind_templates with its template catalog before resolving Template nodes. Slot copies
    and Template defaults are detached persistent Specs, not library-editor
    structural defaults. Whole dict/Mapping Expr declarations raise TypeError
    at construction with the field path and mapping type. Literal mappings
    come from core defaults or FormState input, not authored tree seeds;
    their expr keys remain data. Only Expr nodes become expression envelopes. Ordinary
    strings, including $-prefixed strings, remain literal. Expr initial values
    remove static defaults in this form only; failed evaluation requires input
    instead of falling back to core defaults. Range endpoints authored as None
    are also blank required input, never inherited 0/1 defaults.
    Generated module input omits metadata, including when copying a library
    entry inline. Templates cannot seed metadata (see bind_templates).
    Readout ro_ch remains required input; Pulse has no persistent ro_ch. FieldMeta label, unit,
    decimals, description, group and readonly become Display metadata.
    RangeCfg decimals apply to start and stop, not to the enclosing section.
    LogSweepCfg decimals and unit apply to start and stop, not to expts.
    Readonly fixes the current subtree, not an ancestor's source selection.
    Generated options(env) declares nullable None, family-limited captured keys
    and every editable Inline kind. A key is authored as type=ref/name, or
    style=ref/name for a waveform; inline contents are the Spec's own fields at
    every depth. Inline option values contain only branch tags
    and fields names the selected
    child form. The key option command to_inline (Convert to inline) copies
    supported captured Spec content in one write. An ordinary switch to an
    inline kind starts from the target's defaults and inherits same-name,
    same-editable-type raw fields from the previous module. It does not retain
    a separate draft for the old branch.
    A core_cfg that is a concrete persistent module or waveform Spec builds the
    same Spec form as module_form and requires an empty tree.
    field_order optionally puts named core-cfg fields first at the top level;
    unlisted fields retain their relative order, and nested fields are unchanged.
    Empty order preserves the default. Unknown or duplicate names raise ValueError.
    Nonempty order on a persistent Spec raises ValueError: Spec forms retain
    their inherited field order and validators.
    fixed_elements is a tuple of root-relative FixedElements declarations for
    core cfg Forms. Named mode supplies identity admission and participants
    validation, rejecting duplicate default names with indices. Slot mode fixes
    only an active list's length and leaves all element values editable.
    """

    def __init__(
        self,
        core_cfg: type[C],
        tree: Mapping[str, FormNode],
        *,
        fixed_elements: tuple[FixedElements, ...] = (),
        field_order: tuple[str, ...] = (),
        initial_values: Callable[
            [FormEnv, dict[str, JsonValue]], Mapping[str, JsonValue]
        ]
        | None = None,
    ) -> None:
        if len(set(field_order)) != len(field_order):
            raise ValueError("field_order contains duplicate fields")
        if unknown := set(field_order) - core_cfg.model_fields.keys():
            raise ValueError(f"field_order contains unknown fields: {sorted(unknown)}")
        if field_order and core_cfg in PERSISTENT_SPECS:
            raise ValueError("field_order is supported only for core-cfg Forms")
        self._core_cfg = core_cfg
        self._initial_values = initial_values
        self._section: Section | SpecSection = (
            SpecSection(core_cfg, tree)
            if core_cfg in PERSISTENT_SPECS
            else Section(core_cfg, tree, (), field_order=field_order)
        )
        self.model: type[FormModel] = self._section.model
        if fixed_elements:
            if not issubclass(self.model, FixedElementsForm):
                raise ValueError("Fixed elements require a core cfg Form")
            self.model.fixed_elements = fixed_elements

    @property
    def core_cfg(self) -> type[C]:
        """Return the fixed validated input type; the definition cannot retarget it."""
        return self._core_cfg

    def bind_templates(
        self, templates: Mapping[str, TemplateDef], *, adapter: str
    ) -> None:
        """Bind a detached catalog and validate authored templates before publication.

        The host's registration entry calls this explicitly. adapter is the
        registered definition name, included with the consuming field path in ValueError for unknown IDs,
        incompatible families or malformed seed trees. A seed for module
        metadata raises ValueError with the template id and dotted seed path.
        Seeds for editable fields, including $-prefixed strings, stay literal.
        No sources are read.
        Call before default_input when the tree contains Template nodes.
        Definitions remain immutable and the caller's mapping is never retained.
        """
        self._section.bind_templates(MappingProxyType(dict(templates)), adapter)

    def default_input(self, env: FormEnv) -> FormInput[FormModel]:
        """Build fresh input from captured env; required unresolved names stay absent.

        No sources are refreshed or mutated. initial_values, when supplied,
        receives this same env and the freshly built declared raw defaults dict
        once, before expression evaluation. It may mutate and return that dict
        or return a new complete tree. Its return value is deep-copied and used
        in full, without merging declared defaults. Declared defaults are built
        once per call, even with a factory.
        Source and default factory failures propagate. Unknown factory fields
        raise ValueError; ordinary invalid values remain errors in FormState.
        The shared core checks expression defaults against env. Accepted seeds
        retain the expression envelope on Eval-capable fields; choice defaults
        that accept evaluation store the direct value. Unresolved or invalid
        expressions that were evaluated leave the field unfilled.
        """
        raw = self.model.defaults(env)
        if self._initial_values is not None:
            values = self._initial_values(env, raw)
            if unknown := values.keys() - self.model.model_fields.keys():
                raise ValueError(f"Unknown initial-value fields: {sorted(unknown)}")
            raw = deepcopy(dict(values))
        return self.model.default_input(env, defaults=raw)

    def template_input(
        self,
        template: Template,
        catalog: Mapping[str, TemplateDef],
        env: FormEnv,
    ) -> FormInput[FormModel]:
        """Build fresh creation input for this persistent module or waveform Spec.

        template names a catalog ID, with optional named placeholder bindings and
        relative-path seed overrides. Only template.bindings supplies placeholder
        replacements; missing bindings raise ValueError.
        catalog maps IDs to
        TemplateDef values. env supplies captured parameters and library for
        Expr initial values and Slot resolution. Partial seeds overlay Spec
        defaults; failed Expr initial values leave required fields unfilled.
        Bound Slots keep child library keys; unbound Slots leave required input absent.
        No native cfg or asset is materialized. to_cfg returns the original Spec.

        input.model may be a subclass of this Form's model, specialized for
        this template's Expr requirements and initial values. Build a new
        FormState from the returned input. An inline kind switch uses template
        defaults at that path only when its branch ancestry matches; other
        branches use type defaults. The converter then inherits same-name,
        same-type fields from the previous draft.
        Recompute the same template's initial values with
        input.model.default_input(env); changing templates requires a new state.
        The original Form.model, template, catalog and sources are not modified.
        The input model retains a detached catalog mapping, not the caller's map.

        Core cfg Forms raise TypeError. Unknown IDs, incompatible Spec families,
        unsupported or malformed seed paths raise
        ValueError naming the template or path. Captured-source and default
        factory failures propagate; they never silently use a fallback.
        """
        if not isinstance(self._section, SpecSection):
            raise TypeError("template_input requires a persistent Spec form")
        bound = MappingProxyType(dict(catalog))
        _template_input(template, bound, (self.model,), None)
        editable = editable_spec(self.model, template_seed_tree(template, bound))

        model = new_class(
            f"{self.model.__name__}Template",
            (editable,),
            exec_body=lambda ns: ns.update({"__module__": __name__}),
        )
        if not issubclass(model, FormModel):
            raise TypeError("Template input model must implement FormModel")
        bind_template_defaults((model,), template, bound)
        return model.default_input(env)

    def input_from_spec(self, spec: ConfigBase, env: FormEnv) -> FormInput[FormModel]:
        """Project an existing persistent Spec into fresh input for this Spec form.

        Only Forms built for a persistent Spec accept this; a core cfg Form raises
        TypeError. spec accepts the shared ConfigBase boundary so Form remains
        covariant in its concrete result type. At runtime spec must be exactly
        core_cfg, not a subclass; otherwise raise
        TypeError. Ordinary values and child library keys are copied, and None
        values stay absent like static defaults. Child keys become reference
        objects (see ModuleRef and WaveformRef). Values of unsupported module
        fields are discarded, so to_cfg restores Spec defaults instead of the
        stored values. env supplies the default input that the projection
        overlays; captured source failures propagate. spec is not modified and
        no library entry, asset or native cfg is read.
        """
        if not isinstance(self._section, SpecSection):
            raise TypeError("input_from_spec requires a persistent Spec form")
        if type(spec) is not self.core_cfg:
            raise TypeError(
                f"Expected {self.core_cfg.__name__}, got {type(spec).__name__}"
            )
        state = FormState(self.default_input(env))
        dropped = state.restore_input(
            FormInput(state.input.model, spec_input(self._section.editable, spec)),
            env,
        )
        if dropped:
            raise ValueError(f"Spec values do not fit generated input: {dropped}")
        return state.input

    def spec_preview_content(
        self, input: FormInput[FormModel], preview: FormPreview
    ) -> dict[str, JsonValue]:
        """Project available preview fields into partial persistent Spec JSON.

        Pass input and its evaluated preview from this Spec form. Missing and
        directly invalid leaves are omitted; a child reference becomes its key.
        No evaluation or source lookup occurs. Non-Spec forms raise TypeError.
        """
        if not isinstance(self._section, SpecSection):
            raise TypeError("spec_preview_content requires a persistent Spec form")
        errors = preview.errors.messages if preview.errors else {}
        values = {
            path: value for path, value in preview.values.items() if path not in errors
        }
        if not values:
            return {}
        content = preview_tree(values)
        if not isinstance(content, dict):
            raise TypeError("Spec preview must contain object fields")
        return persistent_input(input.model, content)

    def to_cfg(self, value: FormModel, env: FormEnv) -> C | FormErrors:
        """Convert this form's ordinary result into validated adapter input.

        value must be a result of this generated model or its template_input
        subclass; another model raises TypeError. env is the same captured
        source used by result. Core validation
        failures return FormErrors at their cfg field paths. Unmapped paths
        identify diagnostics that cannot be placed at a generated Form field.
        Conversion does not mutate input or sources. The result type is adapter-owned input, which
        may differ from the experiment cfg built by adapter.run.
        """
        if not isinstance(value, self.model):
            raise TypeError("to_cfg requires this form's generated model result")
        errors: dict[tuple[str | int, ...], str] = {}
        raw = self._section.to_raw(value, env, errors)
        if errors:
            return FormErrors(errors)
        try:
            cfg = self.core_cfg.model_validate(raw)
        except ValidationError as exc:
            messages = {tuple(error["loc"]): error["msg"] for error in exc.errors()}
            section = self._section
            return FormErrors(
                messages,
                frozenset(
                    path
                    for path in messages
                    if not isinstance(section, Section)
                    or not section.preserves_field_path(path)
                ),
            )
        return cfg


def module_form[S: ConfigBase](spec_type: type[S]) -> Form[S]:
    """Build the Form for one concrete persistent module or waveform Spec class.

    spec_type is a member class of ModuleSpec or WaveformSpec, such as PulseSpec
    or PulseReadoutSpec. Union aliases, materialized or native runtime cfgs and
    other classes raise TypeError. The model is a FormModel usable as a
    FormState root or a module field's contents; hosts add choices through
    their own choices(env). to_cfg returns spec_type and keeps child library
    keys without reading the library, assets or building native cfg. A
    key-or-model child is a reference object or the model's own fields; to_cfg
    turns the reference back into its key. Generated input
    omits module metadata, so to_cfg uses the empty metadata default.
    Use input_from_spec to project the editable fields of an existing Spec.
    """
    if spec_type not in PERSISTENT_SPECS:
        raise TypeError(
            f"Not a concrete persistent module or waveform Spec: {spec_type!r}"
        )
    return Form(spec_type, {})
