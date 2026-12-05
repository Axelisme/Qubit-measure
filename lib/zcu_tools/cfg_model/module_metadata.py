"""JSON data carried by modules but not used for execution."""

from math import isfinite
from typing import Annotated

from pydantic import BeforeValidator, JsonValue


# JsonValue in Python mode accepts NaN/inf and empty keys. With
# allow_inf_nan=False, non-finite errors include union tags such as
# a.list.1.dict.b.float; the editor and RPC need paths without those tags.
def _validate_value(value: object, path: str, ancestors: set[int]) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"{path}: expected a finite number")
        return
    if not isinstance(value, (dict, list)):
        raise ValueError(f"{path}: expected a JSON value, got {type(value).__name__}")
    identity = id(value)
    if identity in ancestors:
        raise ValueError(f"{path}: cyclic metadata is not JSON")
    ancestors.add(identity)
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}[{key!r}]"
            if not isinstance(key, str) or not key:
                raise ValueError(f"{child_path}: expected a nonempty string key")
            _validate_value(child, child_path, ancestors)
    else:
        for index, child in enumerate(value):
            _validate_value(child, f"{path}[{index}]", ancestors)
    ancestors.remove(identity)


def _validate_metadata(value: object) -> object:
    if not isinstance(value, dict):
        raise ValueError("metadata: expected a mapping")
    _validate_value(value, "metadata", set())
    return value


# Every key is a nonempty string. Values are finite JSON, including nested nulls.
type ModuleMetadata = Annotated[
    dict[str, JsonValue], BeforeValidator(_validate_metadata)
]
