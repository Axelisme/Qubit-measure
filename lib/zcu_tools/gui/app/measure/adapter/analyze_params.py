from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
    TypeVar,
    get_args,
    get_origin,
    get_type_hints,
)

from pydantic.fields import FieldInfo

from zcu_tools.cfg_model import FieldMeta, get_field_meta

# typing_extensions.Literal is an alias of typing.Literal on Python 3.11+;
# a single-element set suffices.
_LITERAL_ORIGINS = {typing.Literal}
# Accept both typing.Union (Optional[T] / Union[A,B]) and types.UnionType (PEP
# 604, A | B).  get_origin returns the *class* types.UnionType for the latter,
# not typing.Union, so a plain `is typing.Union` guard misses PEP 604 unions.
_UNION_ORIGINS = {typing.Union, types.UnionType}


@dataclass(frozen=True)
class AnalyzeField:
    """One analyze parameter as forms and remote callers present it.

    bare_type is the value type without Optional or Literal. choices lists the
    Literal values in definition order and choice_labels their shown names;
    either is None when not declared. label falls back to the dataclass field
    name. unit, decimals and description repeat the declared FieldMeta hints, or
    None. optional means a blank input is None.
    """

    name: str
    bare_type: type
    choices: list[Any] | None
    label: str
    unit: str | None
    decimals: int | None
    description: str | None
    optional: bool
    choice_labels: tuple[str, ...] | None


def _scalar_type(annotation: Any, name: str) -> tuple[type, list[Any] | None]:
    """Return the runtime type and the Literal choices, or None for a plain scalar.

    Raise TypeError naming the parameter for an empty or mixed-type Literal, and
    for any annotation other than a Literal, bool, int, float or str.
    """
    if get_origin(annotation) in _LITERAL_ORIGINS:
        choices = list(get_args(annotation))
        if not choices:
            raise TypeError(f"Analyze parameter Literal must not be empty: {name}")
        bare_type = type(choices[0])
        if any(type(choice) is not bare_type for choice in choices):
            raise TypeError(
                f"Analyze parameter Literal choices must share one type: {name}"
            )
        return bare_type, choices
    if annotation in {bool, int, float, str}:
        return annotation, None
    raise TypeError(f"Unsupported analyze parameter annotation: {annotation!r}")


def resolve_field_info(
    field: dataclasses.Field[object],
    hints: dict[str, Any],
) -> AnalyzeField:
    """Resolve a dataclass field into its analyze-parameter presentation contract.

    Pass a ``dataclasses.Field`` from the params dataclass and ``hints`` from
    ``get_type_hints(params_cls, include_extras=True)`` for that same dataclass.
    The hints mapping must contain ``field.name``.

    Supported annotations are plain bool/int/float/str, nonempty Literal choices
    sharing one runtime type, and a single Optional[T] of either kind. An outer
    Annotated may wrap any supported annotation; cfg_model's metadata reader
    supplies its FieldMeta. Hints that AnalyzeField does not list have no effect
    here. Literal choices are not restricted to the four plain primitive types.

    Presentation hints do not constrain values; this function does not validate
    precision or values.

    Raise KeyError for a missing hint. Raise TypeError for unsupported annotations,
    empty or mixed-type Literals, choice_labels without one distinct name per choice, or
    unions other than a single Optional[T].
    """
    hint = hints[field.name]
    bare = get_args(hint)[0] if get_origin(hint) is Annotated else hint
    meta = get_field_meta(FieldInfo.from_annotation(hint)) or FieldMeta()

    # Optional[T] (= Union[T, None]) -> the field may be left blank (None): strip
    # the None to resolve T, and flag it so the form renders the "(none)" empty
    # state and the agent may pass null. Only single-type Optional is supported.
    optional = False
    if get_origin(bare) in _UNION_ORIGINS:
        union_args = get_args(bare)
        non_none = [a for a in union_args if a is not type(None)]
        if type(None) not in union_args or len(non_none) != 1:
            raise TypeError(
                f"Unsupported analyze parameter Union (only Optional[T]): {field.name}"
            )
        optional = True
        bare = non_none[0]

    bare_type, choices = _scalar_type(bare, field.name)
    choice_labels = meta.choice_labels
    if choice_labels is not None and (
        len(choice_labels) != len(choices or ())
        or len(set(choice_labels)) != len(choice_labels)
    ):
        raise TypeError(
            f"Analyze parameter choice_labels must name every choice differently: {field.name}"
        )
    return AnalyzeField(
        name=field.name,
        bare_type=bare_type,
        choices=choices,
        label=meta.label or field.name,
        unit=meta.unit,
        decimals=meta.decimals,
        description=meta.description,
        optional=optional,
        choice_labels=choice_labels,
    )


T = TypeVar("T")


def describe_analyze_params(params_cls: type) -> list[dict[str, Any]]:
    """Reflect an analyze-params dataclass into a JSON-safe field spec list.

    Each entry: ``{name, type, label, optional?, choices?, unit?, decimals?,
    description?, default?}``, omitting what the field does not declare. Reuses
    ``resolve_field_info`` so the description matches the runtime contract.
    Returns ``[]`` for NoneType (no inputs) or other non-dataclass types.
    """
    if not dataclasses.is_dataclass(params_cls):
        return []
    fields = dataclasses.fields(params_cls)
    hints = get_type_hints(params_cls, include_extras=True)
    out: list[dict[str, Any]] = []
    for field in fields:
        info = resolve_field_info(field, hints)
        entry: dict[str, Any] = {
            "name": info.name,
            "type": info.bare_type.__name__,
            "label": info.label,
        }
        if info.optional:
            entry["optional"] = True
        if info.choices is not None:
            entry["choices"] = list(info.choices)
        if info.unit is not None:
            entry["unit"] = info.unit
        if info.decimals is not None:
            entry["decimals"] = info.decimals
        if info.description is not None:
            entry["description"] = info.description
        if field.default is not dataclasses.MISSING:
            entry["default"] = field.default
        out.append(entry)
    return out


def reconstruct_params(params_cls: type[T], form_values: dict[str, Any]) -> T:
    """Build declared inputs; NoneType accepts only an empty field mapping."""
    if params_cls is type(None):
        if form_values:
            raise RuntimeError(
                f"Unknown analyze params: {', '.join(sorted(form_values))}"
            )
        return params_cls()
    if not dataclasses.is_dataclass(params_cls):
        raise TypeError(f"Analyze params must be a dataclass type: {params_cls!r}")

    fields = dataclasses.fields(params_cls)
    hints = get_type_hints(params_cls, include_extras=True)
    field_names = {field.name for field in fields}

    extra = set(form_values) - field_names
    if extra:
        names = ", ".join(sorted(extra))
        raise RuntimeError(f"Unknown analyze params: {names}")

    missing = field_names - set(form_values)
    if missing:
        names = ", ".join(sorted(missing))
        raise RuntimeError(f"Missing analyze params: {names}")

    kwargs: dict[str, Any] = {}
    for field in fields:
        info = resolve_field_info(field, hints)
        raw = form_values[field.name]
        if info.optional and raw is None:
            kwargs[field.name] = None
            continue
        value = _coerce_analyze_value(field.name, info.bare_type, raw)
        if info.choices is not None and value not in info.choices:
            raise RuntimeError(
                f"Analyze param {field.name!r} must be one of {info.choices}, got {value!r}"
            )
        kwargs[field.name] = value

    return params_cls(**kwargs)


def _coerce_analyze_value(name: str, bare_type: type, raw: Any) -> Any:
    if bare_type is bool:
        if not isinstance(raw, bool):
            raise RuntimeError(
                f"Analyze param {name!r} expects bool, got {type(raw).__name__}"
            )
        return raw
    if bare_type is int:
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise RuntimeError(
                f"Analyze param {name!r} expects int, got {type(raw).__name__}"
            )
        return raw
    if bare_type is float:
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            raise RuntimeError(
                f"Analyze param {name!r} expects float, got {type(raw).__name__}"
            )
        return float(raw)
    if bare_type is str:
        if not isinstance(raw, str):
            raise RuntimeError(
                f"Analyze param {name!r} expects str, got {type(raw).__name__}"
            )
        return raw
    raise TypeError(f"Unsupported analyze parameter annotation: {bare_type!r}")
