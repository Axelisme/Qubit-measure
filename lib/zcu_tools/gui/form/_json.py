"""JSON boundary conversion, including ordinary Pydantic default values."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

from pydantic import BaseModel, JsonValue

from zcu_tools.core.complex_codec import encode_complex

if TYPE_CHECKING:
    from .model import FormValue, FormWritePath


def copy_json(value: object) -> JsonValue:
    """Detach finite JSON data; non-JSON values or non-string keys raise ValueError."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        return value
    if isinstance(value, list):
        return [copy_json(item) for item in value]
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            result[key] = copy_json(item)
        return result
    raise ValueError(f"Not JSON data: {type(value).__name__}")


def copy_object(value: object) -> dict[str, JsonValue]:
    """Detach a finite JSON object; other envelopes raise ValueError."""
    copied = copy_json(value)
    if not isinstance(copied, dict):
        raise ValueError("Form JSON input must be an object")
    return copied


def expr_text(value: JsonValue) -> str | None:
    """Return the text of an Expr envelope, exactly {"expr": <str>}, else None.

    Any other value, including an object with extra keys or non-string
    text, is not an Expr envelope and returns None.
    """
    if isinstance(value, dict) and set(value) == {"expr"}:
        text = value["expr"]
        if isinstance(text, str):
            return text
    return None


def input_leaves(
    data: JsonValue, path: tuple[str | int, ...] = ()
) -> dict[tuple[str | int, ...], JsonValue]:
    """Read raw input leaves without evaluating expressions or applying defaults.

    Exactly {"expr": <str>} and single-key complex tags stay whole. Ordinary
    objects expand by field name, including objects with an expr field plus
    other keys. Lists of objects expand by original index; scalar lists stay
    whole. Returned values borrow data and must not be mutated.
    """
    if (
        isinstance(data, dict)
        and expr_text(data) is None
        and set(data) != {"__complex__"}
    ):
        result: dict[tuple[str | int, ...], JsonValue] = {}
        for name, value in data.items():
            result.update(input_leaves(value, (*path, name)))
        return result
    if isinstance(data, list) and data and all(isinstance(item, dict) for item in data):
        result = {}
        for index, value in enumerate(data):
            result.update(input_leaves(value, (*path, index)))
        return result
    return {path: data}


def preview_tree(values: Mapping[FormWritePath, FormValue]) -> JsonValue:
    """Reassemble relative preview leaves as detached JSON.

    Empty input returns None. Missing mapping keys stay absent and missing
    list positions stay null so later elements keep their original indexes.
    Mixed object/list segments at one node raise RuntimeError. Leaf values
    use the ordinary JSON encoding for tuples and complex scalars.
    """
    if () in values:
        return default_json(values[()])
    if not values:
        return None
    grouped: dict[str | int, dict[FormWritePath, FormValue]] = {}
    for path, value in values.items():
        grouped.setdefault(path[0], {})[path[1:]] = value
    if all(isinstance(name, int) for name in grouped):
        positions = {
            name: children
            for name, children in grouped.items()
            if isinstance(name, int)
        }
        return [
            preview_tree(positions.get(index, {}))
            for index in range(max(positions) + 1)
        ]
    if any(not isinstance(name, str) for name in grouped):
        raise RuntimeError("Conflicting Form preview object/list paths")
    return {
        name: preview_tree(children)
        for name, children in grouped.items()
        if isinstance(name, str)
    }


def default_json(value: object) -> JsonValue:
    """Encode an ordinary value as finite JSON, including models, tuples and complex."""
    if isinstance(value, BaseModel):
        return default_json(value.model_dump(mode="python"))
    if isinstance(value, complex):
        return copy_json(encode_complex(value))
    if isinstance(value, (list, tuple)):
        return [default_json(item) for item in value]
    if isinstance(value, Mapping):
        return copy_object({key: default_json(item) for key, item in value.items()})
    return copy_json(value)
