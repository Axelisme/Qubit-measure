"""Public measure wire types for one current, single-layer Form observation."""

from typing import Literal, TypedDict

from pydantic import JsonValue

from zcu_tools.gui.form import (
    FormDescription,
    FormFieldDescription,
)
from zcu_tools.gui.form_adapter import LogicalFieldObservation

from .form_errors import FormError
from .handlers._wire_values import context_wire_value


class FormConstraintsWire(TypedDict):
    """Leaf hints: ge/gt and le/lt are inclusive/exclusive numeric bounds.

    min_length/max_length are string or container bounds; pattern is a string
    regular expression. None means undeclared. Hints do not replace validation.
    """

    ge: int | float | None
    gt: int | float | None
    le: int | float | None
    lt: int | float | None
    min_length: int | None
    max_length: int | None
    pattern: str | None


class FormCommandWire(TypedDict):
    """Available command: name is the run_command identifier; label is UI text."""

    name: str
    label: str


class FormInputCommandWire(FormCommandWire):
    """target is the replaced model path; inputs are participating field paths."""

    target: list[str | int]
    inputs: list[list[str | int]]


class FormOptionWire(TypedDict):
    """Ordered option: label is UI text; value is detached writable input JSON.

    commands lists actions available when this option is selected. No child
    descriptions or captured sources are included.
    """

    label: str
    value: JsonValue
    commands: list[FormCommandWire]


class FormElementWire(TypedDict):
    """One fixed element: original index, captured name and canonical typed path."""

    index: int
    name: str
    path: list[str | int]


class FormFieldWire(TypedDict):
    """Single field metadata, without recursive children or validation branches.

    path is the full typed field/index path. name is the field name, or a
    FixedList element's captured name. elements lists original indexes, names
    and paths for kind="elements", otherwise None. kind names
    the control category. title is display text; description/unit/placeholder
    are optional text. decimals is display precision, not rounding input.
    hidden omits a UI row, group names a same-level UI group, collapsed is an
    initial model fold hint. can_expand reports structural expandability, not
    guaranteed nonempty children, without running child hooks.
    nullable permits null, expression permits Expr.
    choices is a legal-value list or None when undeclared. options is the
    ordered selector list or None for a non-selector. selected is the first
    matching index or None for missing/no match. selection_fixed means the
    annotation permits one non-null selector branch at this level, without
    freezing inner choices; nullable None is an enable/disable capability, not
    a branch, even while disabled. It carries no value and ignores dynamic
    menu size. fixed
    constrains the complete value, fixed_value is meaningful only when fixed.
    Both flags may be true. constraints are hints. commands lists field actions
    with target and participating inputs. selector=False hides the dropdown,
    retaining options and active structure.
    """

    path: list[str | int]
    name: str
    kind: Literal[
        "model",
        "elements",
        "integer",
        "number",
        "complex",
        "string",
        "boolean",
        "sequence",
        "mapping",
        "literal",
        "enum",
        "union",
        "unknown",
    ]
    title: str
    description: str | None
    unit: str | None
    placeholder: str | None
    decimals: int | None
    hidden: bool
    group: str | None
    collapsed: bool
    can_expand: bool
    nullable: bool
    expression: bool
    choices: list[JsonValue] | None
    options: list[FormOptionWire] | None
    selected: int | None
    selection_fixed: bool
    fixed: bool
    readonly: bool
    fixed_value: JsonValue
    constraints: FormConstraintsWire
    commands: list[FormInputCommandWire]
    selector: bool
    elements: list[FormElementWire] | None


class FormDescriptionWire(TypedDict):
    """path is the requested model-field path, [] for root.

    target is field metadata, None only at root. children contains only direct
    metadata in declaration order, with canonical paths through flattened
    wrappers. Leaves, refs, disabled models and unmatched selectors have none.
    """

    path: list[str | int]
    target: FormFieldWire | None
    children: list[FormFieldWire]


def description_wire(description: FormDescription) -> FormDescriptionWire:
    """Encode core metadata without resolving annotations or evaluating hooks.

    description is a core single-layer result; the returned JSON containers are
    detached by that owner. No schema generation, source reads or mutation run.
    """
    return {
        "path": list(description.path),
        "target": _field_wire(description.target)
        if description.target is not None
        else None,
        "children": [_field_wire(child) for child in description.children],
    }


def _field_wire(field: FormFieldDescription) -> FormFieldWire:
    hints = field.constraints
    return {
        "path": list(field.path),
        "name": field.name,
        "kind": field.kind,
        "elements": None
        if field.elements is None
        else [
            {"index": item.index, "name": item.name, "path": list(item.path)}
            for item in field.elements
        ],
        "title": field.title,
        "description": field.description,
        "unit": field.unit,
        "placeholder": field.placeholder,
        "decimals": field.decimals,
        "hidden": field.hidden,
        "group": field.group,
        "collapsed": field.collapsed,
        "can_expand": field.can_expand,
        "nullable": field.nullable,
        "expression": field.expression,
        "choices": list(field.choices) if field.choices is not None else None,
        "options": [
            {
                "label": option.label,
                "value": option.value,
                "commands": [
                    {"name": command.name, "label": command.label}
                    for command in option.commands
                ],
            }
            for option in field.options
        ]
        if field.options is not None
        else None,
        "selected": field.selected,
        "selector": field.selector,
        "selection_fixed": field.selection_fixed,
        "fixed": field.fixed,
        "readonly": field.readonly,
        "fixed_value": field.fixed_value,
        "commands": [
            {
                "name": item.name,
                "label": item.label,
                "target": list(item.target),
                "inputs": [list(path) for path in item.inputs],
            }
            for item in field.commands
        ],
        "constraints": {
            "ge": hints.ge,
            "gt": hints.gt,
            "le": hints.le,
            "lt": hints.lt,
            "min_length": hints.min_length,
            "max_length": hints.max_length,
            "pattern": hints.pattern,
        },
    }


class RecipeSelectorWire(TypedDict):
    """Generated selector identity, not inferred from its authored envelope.

    mode distinguishes explicit key/inline, null disabled, absent missing and
    unresolved draft. key is the actual key only in key mode, otherwise None.
    available_keys is the captured ordered menu; its size does not imply locks.
    """

    mode: Literal["key", "inline", "disabled", "missing", "unresolved"]
    key: str | None
    available_keys: list[str]


class RecipeSourceWire(TypedDict):
    """Nearest captured ref providing a logical value.

    selector_path identifies that logical selector, key its actual library key,
    source_kind its module/waveform namespace, and spec_path the true persistent
    field path from that Spec root (empty for the selector itself).
    """

    selector_path: list[str | int]
    key: str
    source_kind: Literal["module", "waveform"]
    spec_path: list[str | int]


class DraftDescription(FormDescriptionWire):
    """One active logical layer plus same-turn draft observations.

    input_present distinguishes missing input from null; input omits generated
    wrappers. value is the ordinary observation, with value_status reporting
    whether it is available, missing or unavailable. errors are local Form
    errors. selector describes the target, source the nearest captured ref;
    either is None if absent. readonly includes refs and declaration locks.
    """

    input_present: bool
    input: JsonValue
    value: JsonValue
    value_status: Literal["available", "missing", "unavailable"]
    errors: list[FormError]
    selector: RecipeSelectorWire | None
    source: RecipeSourceWire | None
    readonly: bool


def draft_description_wire(
    observation: LogicalFieldObservation, input: JsonValue
) -> DraftDescription:
    """Serialize a logical observation and its projected authored input.

    input is the value at the requested path with generated wrappers removed.
    This does not resolve sources or evaluate input. Ordinary values use the
    existing JSON/complex codec and containers are detached.
    """
    selector = observation.selector
    source = observation.source
    target = observation.description.target
    return {
        **description_wire(observation.description),
        "input_present": observation.input_present,
        "input": input,
        "value": context_wire_value(observation.value),
        "errors": [
            {"path": list(path), "message": message}
            for path, message in (
                observation.errors.messages.items() if observation.errors else ()
            )
        ],
        "value_status": observation.value_status,
        "selector": {
            "mode": selector.mode,
            "key": selector.key,
            "available_keys": list(selector.available_keys),
        }
        if selector is not None
        else None,
        "source": {
            "selector_path": list(source.selector_path),
            "key": source.key,
            "source_kind": source.source_kind,
            "spec_path": list(source.spec_path),
        }
        if source is not None
        else None,
        "readonly": observation.readonly
        or (
            target is not None
            and (target.readonly or target.fixed or target.selection_fixed)
        ),
    }
