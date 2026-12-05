"""Single source of truth for a wire method's parameter contract.

A ``ParamSpec`` declares one parameter's name, JSON type, requiredness and
default, and optional string enum. Enum declarations fail fast on empty or
invalid choices and defaults. The dispatcher validates incoming params against a method's ParamSpec
tuple *before* calling the handler, so the handler receives already-typed
values. The same specs generate the MCP ``inputSchema`` (Step 7), so the wire
type contract and the runtime validation can never drift.

Validation semantics intentionally mirror the legacy ``wire._require_*`` /
``_optional_*`` helpers exactly:

- ``STRING`` required: must be a non-empty string.
- ``STRING`` optional: may be absent/None; if present must be a string (empty ok).
- ``INTEGER``: must be int, ``bool`` rejected (bool is an int subclass).
- ``NUMBER``: must be int/float, ``bool`` rejected; coerced to float.
- ``BOOLEAN``: must be bool.
- ``OBJECT``: must be a dict.
- ``JSON``: must be present and JSON-serializable (value passed through).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher, get_close_matches
from enum import Enum
from typing import Literal, NotRequired, TypedDict

from .errors import ErrorCode, RemoteError

SchemaJsonType = Literal[
    "string", "integer", "number", "boolean", "object", "array", "null"
]


class SchemaProperty(TypedDict, total=False):
    """One property schema; omitted type accepts any JSON value.

    type is the JSON primitive/container kind, or a type list including null.
    items declares array element shape.
    minItems/maxItems are nonnegative array lengths. enum lists allowed strings
    and includes None when null is admitted.
    minimum/maximum are inclusive numeric limits for schema consumers.
    description is human-readable parameter guidance. Absent fields impose no
    corresponding constraint; defaults remain ParamSpec-owned, not schema fields.
    """

    type: SchemaJsonType | list[SchemaJsonType]
    items: SchemaProperty
    minItems: int
    maxItems: int
    minimum: float
    maximum: float
    enum: list[str | None]
    description: str


class InputSchema(TypedDict):
    """Method's agent-facing object schema.

    type is always object. properties maps visible parameter names to schemas.
    required lists mandatory visible names; omission means none are mandatory.
    """

    type: Literal["object"]
    properties: dict[str, SchemaProperty]
    required: NotRequired[list[str]]


class JsonType(str, Enum):
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    OBJECT = "object"
    JSON = "json"  # any JSON-serializable value
    ARRAY = "array"  # list container; schema items are ParamSpec-owned
    NUMBER_PAIRS = "number_pairs"  # nonempty array of finite numeric pairs


@dataclass(frozen=True)
class NumberPairs:
    """Owned tuple of finite numeric pairs decoded from a nonempty JSON list.

    values contains (first, second) float pairs in caller-declared units.
    Construction validates/coerces these immutable pairs. from_wire also accepts
    an existing validated carrier for already-decoded command dispatch. Empty or
    malformed data, bool, nonfinite numbers and overflow raise
    RemoteError(INVALID_PARAMS), preserving conversion causes.
    """

    values: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _owned_number_pairs(self.values))

    @classmethod
    def from_wire(cls, value: object) -> NumberPairs:
        """Decode JSON list or retain validated carrier; INVALID_PARAMS rejects others."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, list) or not value:
            raise RemoteError(
                ErrorCode.INVALID_PARAMS, "number pairs must be a nonempty JSON list"
            )
        pairs: list[tuple[float, float]] = []
        for pair in value:
            if not isinstance(pair, list) or len(pair) != 2:
                raise RemoteError(
                    ErrorCode.INVALID_PARAMS,
                    "each number pair must be a two-number JSON list",
                )
            pairs.append((_pair_number(pair[0]), _pair_number(pair[1])))
        return cls(tuple(pairs))


def _pair_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, "number pairs require numeric values"
        )
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, "number pairs require finite values"
        ) from exc
    if not math.isfinite(number):
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, "number pairs require finite values"
        )
    return number


def _owned_number_pairs(value: object) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, tuple) or not value:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, "number pairs must be a nonempty tuple"
        )
    pairs: list[tuple[float, float]] = []
    for pair in value:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise RemoteError(
                ErrorCode.INVALID_PARAMS, "each number pair must have two values"
            )
        pairs.append((_pair_number(pair[0]), _pair_number(pair[1])))
    return tuple(pairs)


def _validate_string_enum(values: tuple[object, ...]) -> None:
    if not values or any(not isinstance(value, str) for value in values):
        raise ValueError("enum must be a non-empty tuple of strings")
    if len(set(values)) != len(values):
        raise ValueError("enum must not contain duplicates")


@dataclass(frozen=True)
class ParamSpec:
    """One wire parameter and its agent-facing declaration.

    name is the literal key; json_type selects primitive admission. required
    requires the key. nullable admits explicit null as None when True; False
    keeps legacy null handling (required rejects, optional delivers default).
    Absent optional keys use default unless omit_when_missing is True.
    description documents the input. mcp_hidden omits it only from MCP schemas.
    enum restricts STRING membership. array_item_type declares ARRAY schema
    items (string by default, number, or path_segment for names and indexes),
    without changing handler validation.
    minimum/maximum declare inclusive numeric schema limits; None omits a limit.
    Domain handlers own range validation, including dependent ranges.
    omit_when_missing omits absent keys from handler params when True; explicit
    null still reaches the handler as None. It requires optional/default=None.
    False preserves the usual absent/null/default behavior and does not affect
    schema requiredness. Invalid declarations raise ValueError at construction.
    """

    name: str
    json_type: JsonType
    required: bool = True
    default: object = None
    description: str = ""
    # When True the param is validated and reaches the handler as usual, but is
    # omitted from the MCP inputSchema — a wire-only param the mcp layer fills
    # (e.g. ``expected_versions``), never surfaced to the agent.
    mcp_hidden: bool = False
    enum: tuple[str, ...] | None = None
    # ARRAY schema element kind, not element validation. Other kinds keep string.
    # Domain handlers still own element type, shape, finite values and reasons.
    array_item_type: Literal["string", "number", "path_segment"] = "string"
    minimum: float | None = None
    maximum: float | None = None
    omit_when_missing: bool = False
    nullable: bool = False

    def __post_init__(self) -> None:
        if self.omit_when_missing and (self.required or self.default is not None):
            raise ValueError("omit_when_missing requires optional with default=None")
        if self.array_item_type not in ("string", "number", "path_segment"):
            raise ValueError("array_item_type must be string, number, or path_segment")
        if self.json_type is not JsonType.ARRAY and self.array_item_type != "string":
            raise ValueError("array_item_type requires an ARRAY parameter")
        if self.enum is None:
            return
        if self.json_type is not JsonType.STRING:
            raise ValueError("enum requires a STRING parameter")
        _validate_string_enum(self.enum)
        if self.default is not None and self.default not in self.enum:
            raise ValueError("default must belong to enum")


def _coerce_numeric_param(spec: ParamSpec, value: object) -> int | float:
    """Coerce a present INTEGER or NUMBER value, rejecting bool and wrong types.

    Float overflow raises INVALID_PARAMS with the conversion failure as cause.
    """
    jt = spec.json_type
    if jt is JsonType.INTEGER:
        if isinstance(value, bool) or not isinstance(value, int):
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"'{spec.name}' must be an integer, got {type(value).__name__}",
            )
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RemoteError(
            ErrorCode.INVALID_PARAMS,
            f"'{spec.name}' must be a number, got {type(value).__name__}",
        )
    try:
        return float(value)
    except OverflowError as exc:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS,
            f"'{spec.name}' must be representable as a float",
        ) from exc


def _coerce_scalar_param(spec: ParamSpec, value: object) -> str | int | float | bool:
    """Validate a present STRING, BOOLEAN, INTEGER or NUMBER parameter.

    Return its typed scalar; invalid type or required empty string raises
    INVALID_PARAMS, and numeric conversion failures retain their cause.
    """
    jt = spec.json_type
    if jt is JsonType.STRING:
        if not isinstance(value, str):
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"'{spec.name}' must be a string, got {type(value).__name__}",
            )
        if spec.required and not value:
            raise RemoteError(
                ErrorCode.INVALID_PARAMS, f"'{spec.name}' must be non-empty"
            )
        return value
    if jt is JsonType.BOOLEAN:
        if not isinstance(value, bool):
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"'{spec.name}' must be a boolean, got {type(value).__name__}",
            )
        return value
    return _coerce_numeric_param(spec, value)


def _coerce_param(spec: ParamSpec, value: object, *, present: bool) -> object:
    """Apply omission/default rules, then coerce the supplied declared wire value.

    Missing required, malformed or out-of-enum values raise RemoteError.
    JSON and float conversion errors retain their causes.
    """
    if not present:
        if spec.required:
            raise RemoteError(ErrorCode.INVALID_PARAMS, f"missing '{spec.name}'")
        return spec.default
    if value is None:
        if spec.nullable:
            return None
        if spec.required:
            raise RemoteError(ErrorCode.INVALID_PARAMS, f"missing '{spec.name}'")
        return spec.default
    decoded = _coerce_supplied_value(spec, value)
    if spec.enum is not None and decoded not in spec.enum:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS,
            f"'{spec.name}' must be one of {spec.enum!r}",
        )
    return decoded


def _coerce_supplied_value(spec: ParamSpec, value: object) -> object:
    """Validate/coerce a present non-null value; preserve conversion causes.

    Presence, nullable and default admission have already run. This step only
    applies the declared JSON type and leaves enum/range policy to its owner.
    """
    jt = spec.json_type
    if (
        jt is JsonType.STRING
        or jt is JsonType.INTEGER
        or jt is JsonType.NUMBER
        or jt is JsonType.BOOLEAN
    ):
        return _coerce_scalar_param(spec, value)
    if jt is JsonType.OBJECT:
        if not isinstance(value, dict):
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"'{spec.name}' must be an object, got {type(value).__name__}",
            )
        return value
    if jt is JsonType.ARRAY:
        if not isinstance(value, list):
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"'{spec.name}' must be a list, got {type(value).__name__}",
            )
        return value
    if jt is JsonType.NUMBER_PAIRS:
        return NumberPairs.from_wire(value)
    if jt is JsonType.JSON:
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"'{spec.name}' must be JSON-serializable",
            ) from exc
        return value
    raise RemoteError(  # pragma: no cover - exhaustive guard
        ErrorCode.INTERNAL, f"unhandled json_type {jt!r}"
    )


def validate_params(
    specs: tuple[ParamSpec, ...], params: Mapping[str, object]
) -> dict[str, object]:
    """Validate ``params`` against ``specs``; return a name -> typed-value dict.

    Only declared params are returned. A missing required, malformed, or
    out-of-enum value raises ``RemoteError(INVALID_PARAMS)`` with the method's
    parameter table (``data["params"]``) and undeclared names with any close
    suggestions (``data["unknown"]``). The message includes the same details.
    Conversion failures retain their cause. Undeclared names do not affect success.
    """
    out: dict[str, object] = {}
    for spec in specs:
        present = spec.name in params
        if spec.omit_when_missing and not present:
            continue
        value = params.get(spec.name)
        try:
            out[spec.name] = _coerce_param(spec, value, present=present)
        except RemoteError as exc:
            if exc.code is not ErrorCode.INVALID_PARAMS:
                raise
            raise _param_error_with_details(exc, specs, params) from exc.__cause__
    return out


def _param_error_with_details(
    error: RemoteError, specs: tuple[ParamSpec, ...], params: Mapping[str, object]
) -> RemoteError:
    """Attach declared parameters and unknown-name hints to the first error."""
    table: list[dict[str, object]] = []
    entries: list[str] = []
    for spec in specs:
        kind = schema_property(spec).get("type", "json")
        table.append({"name": spec.name, "type": kind, "required": spec.required})
        type_label = " | ".join(kind) if isinstance(kind, list) else kind
        required_label = "required" if spec.required else "optional"
        entries.append(f"{spec.name!r} ({type_label}, {required_label})")
    declared = tuple(spec.name for spec in specs)
    unknown: list[dict[str, str]] = []
    hints: list[str] = []
    for name in params:
        if name in declared:
            continue
        suggestion = _suggest_param_name(name, declared)
        if suggestion is None:
            unknown.append({"name": name})
            hints.append(repr(name))
        else:
            unknown.append({"name": name, "suggestion": suggestion})
            hints.append(f"{name!r} -> {suggestion!r}")
    message = f"{error.message}; params: {', '.join(entries)}"
    if hints:
        message += f"; unknown params: {', '.join(hints)}"
    return RemoteError(
        error.code,
        message,
        reason=error.reason,
        data={**(error.data or {}), "params": table, "unknown": unknown},
    )


def _suggest_param_name(name: str, declared: tuple[str, ...]) -> str | None:
    """Prefer a spelling match, then try substantial reordered letter overlap."""
    matches = get_close_matches(name, declared, n=1)
    if matches:
        return matches[0]
    if len(name) < 4:
        return None
    # Compare reordered letters for cases like "command" vs "name". Requiring
    # four-letter names and more than half overlap avoids one- or two-letter hits.
    letters = sorted(name)
    score, candidate = max(
        (
            (SequenceMatcher(None, letters, sorted(option)).ratio(), option)
            for option in declared
            if len(option) >= 4
        ),
        default=(0.0, ""),
    )
    return candidate if score > 0.5 else None


def schema_property(spec: ParamSpec) -> SchemaProperty:
    """Render one ParamSpec as a JSON-schema property (for MCP inputSchema).

    ``JsonType.JSON`` renders with NO ``type`` key at all — an untyped schema is
    the correct JSON-schema spelling of "any JSON value". A ``type`` union that
    lists ``"string"`` lets the MCP client coerce a number (e.g. ``0.2``) against
    the string member and send ``"0.2"``, which then fails a downstream float
    field check. Omitting ``type`` means the client passes the value through
    untouched (a number stays a number), so a JSON param never gets stringified.
    """
    prop: SchemaProperty = {}
    if spec.json_type is JsonType.ARRAY:
        # Concrete array/item kinds prevent MCP clients from stringifying values.
        # Element validation remains with the handler, not this schema projection.
        prop["type"] = "array"
        if spec.array_item_type == "path_segment":
            prop["minItems"] = 1
            prop["items"] = {"type": ["string", "integer"], "minimum": 0}
        else:
            prop["items"] = {"type": spec.array_item_type}
    elif spec.json_type is JsonType.NUMBER_PAIRS:
        prop.update(
            type="array",
            minItems=1,
            items={
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "number"},
            },
        )
    elif spec.json_type is not JsonType.JSON:
        scalar_types: dict[JsonType, SchemaJsonType] = {
            JsonType.STRING: "string",
            JsonType.INTEGER: "integer",
            JsonType.NUMBER: "number",
            JsonType.BOOLEAN: "boolean",
            JsonType.OBJECT: "object",
        }
        prop["type"] = scalar_types[spec.json_type]
    if spec.nullable and "type" in prop:
        declared_type = prop["type"]
        if isinstance(declared_type, str):
            prop["type"] = [declared_type, "null"]
    if spec.minimum is not None:
        prop["minimum"] = spec.minimum
    if spec.maximum is not None:
        prop["maximum"] = spec.maximum
    if spec.enum is not None:
        prop["enum"] = [*spec.enum, None] if spec.nullable else list(spec.enum)
    if spec.description:
        prop["description"] = spec.description
    return prop


def build_input_schema(specs: tuple[ParamSpec, ...]) -> InputSchema:
    """Render a method's ParamSpec tuple as a JSON-schema object.

    ``mcp_hidden`` params are wire-only (mcp-filled) and excluded from the
    agent-facing schema.
    """
    visible = tuple(spec for spec in specs if not spec.mcp_hidden)
    properties = {spec.name: schema_property(spec) for spec in visible}
    required = [spec.name for spec in visible if spec.required]
    schema: InputSchema = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema
