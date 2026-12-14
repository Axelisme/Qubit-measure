"""Detached author field views of the GUI's single-layer description wire.

This module projects the public app wire. It does not generate defaults,
resolve library entries, evaluate input, or reconstruct a CfgSchema tree.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, TypeAdapter

from zcu_tools.cfg_model import Expr
from zcu_tools.core.complex_codec import encode_complex
from zcu_tools.format_version import YamlValue
from zcu_tools.mcp.measure.session import GuiRpcError

type RecipeFieldPath = tuple[str | int, ...]
"""Logical field names and original list indexes; numeric strings stay names."""


def dotted_path(path: object) -> RecipeFieldPath:
    """Decode a nonempty dotted recipe path into logical owner segments.

    Decimal segments address original list positions. Empty/blank segments and
    negative indexes and non-string carriers raise ValueError.
    """
    if not isinstance(path, str) or not path:
        raise ValueError("field must be a nonempty dotted string")
    parts = path.split(".")
    if any(not part or part != part.strip() or part.startswith("-") for part in parts):
        raise ValueError("field requires nonblank names or nonnegative indexes")
    return tuple(int(part) if part.isdecimal() else part for part in parts)


def field_path(path: Sequence[object]) -> RecipeFieldPath:
    """Return validated logical path segments without resolving owner fields.

    Strings are literal names and nonnegative integers are original list indexes.
    Booleans, blank names and dotted-string carriers raise ValueError.
    """
    if isinstance(path, (str, bytes, bytearray)) or not path:
        raise ValueError("field must be a nonempty typed path")
    segments: list[str | int] = []
    for part in path:
        if (isinstance(part, str) and part and part == part.strip()) or (
            type(part) is int and part >= 0
        ):
            segments.append(part)
        else:
            raise ValueError("field requires nonblank names or nonnegative int indexes")
    return tuple(segments)


@dataclass(frozen=True)
class RecipeFormError:
    """One Form validation failure from the current atomic observation.

    path is the absolute model path, with integer indexes for container items;
    an empty tuple addresses the whole Form. message is the owner's diagnostic.
    No error is synthesized from absent preview values.
    """

    path: tuple[str | int, ...]
    message: str


def encode_form_value(value: object) -> YamlValue:
    """Encode a named Form value for the GUI RPC without evaluating it.

    Format authority: lib/zcu_tools/gui/form/README.md (FormInput/expression
    and complex tags) and draft RPC observations. Accept
    scalar values, Expr, BaseModel and nested string-keyed mappings/sequences.
    Models retain concrete subclass fields. Unsupported values or non-string
    mapping keys raise TypeError. Schema and source validation stay with GUI.
    """
    if isinstance(value, Expr):
        return {"expr": value.text}
    if isinstance(value, BaseModel):
        return encode_form_value(value.model_dump(mode="python", serialize_as_any=True))
    if isinstance(value, complex):
        return {
            key: encode_form_value(item) for key, item in encode_complex(value).items()
        }
    if isinstance(value, Mapping):
        encoded: dict[str, YamlValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("Form input mapping keys must be strings")
            encoded[key] = encode_form_value(item)
        return encoded
    if isinstance(value, (list, tuple)):
        return [encode_form_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported Form input value: {type(value).__name__}")


def wire_object(value: object) -> dict[str, object]:
    """Validate an object received from the GUI without accepting bad keys."""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise GuiRpcError("Expected a GUI object", reason="incompatible_wire")
    return dict(value)


def wire_value(value: object) -> YamlValue:
    """Detach ordinary JSON/YAML values without resolving Form tags."""
    try:
        return TypeAdapter(YamlValue).validate_python(value)
    except ValueError as error:
        raise GuiRpcError("Invalid GUI value", reason="incompatible_wire") from error
