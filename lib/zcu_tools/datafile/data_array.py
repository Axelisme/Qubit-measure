"""In-memory labeled arrays, independent of HDF5 and experiment schemas."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

ArrayScalar = bool | int | float | complex | str
ArrayValues = (
    ArrayScalar
    | list[bool]
    | list[int]
    | list[float]
    | list[complex]
    | list[str]
    | list[ArrayScalar]
    | tuple[ArrayScalar, ...]
    | NDArray[np.generic]
)
AttrScalar = str | int | float | bool
AttrValue = AttrScalar | Sequence[AttrScalar]

_SCALAR_DTYPES = {
    bool: np.dtype(np.bool_),
    int: np.dtype(np.int64),
    float: np.dtype(np.float64),
    complex: np.dtype(np.complex128),
    str: np.dtype(np.str_),
}
_ATTR_TYPES = (str, int, float, bool)


@dataclass(frozen=True, init=False, eq=False)
class DataArray:
    """A NumPy array with ordered dimension names, storage unit and annotations.

    Python scalars and homogeneous one-dimensional lists/tuples become arrays
    with bool, int64, float64, complex128 or Unicode dtype. An untyped empty
    sequence becomes float64; supply an ndarray to choose a different dtype.
    Numeric ndarrays keep their dtype and are not copied. Byte-string ndarrays
    decode as UTF-8. Unsupported dtypes and mixed sequences raise ValueError.

    dims=None defers the single dimension's name to the container key; scalars
    use dims=(). Repeated names are allowed, but must have matching lengths.
    unit is the unit of values (empty for unitless). attrs is a read-only copy
    of supplemental text, int64, float64, or boolean scalars or homogeneous 1D
    sequences, normalized to tuples. No nested values or nulls are allowed.
    """

    values: NDArray[np.generic]
    dims: tuple[str, ...] | None
    unit: str
    attrs: Mapping[str, AttrScalar | tuple[AttrScalar, ...]]

    def __init__(
        self,
        values: ArrayValues,
        dims: tuple[str, ...] | None = None,
        unit: str = "",
        attrs: Mapping[str, AttrValue] | None = None,
    ) -> None:
        array = _array(values)
        if array.ndim != (1 if dims is None else len(dims)):
            raise ValueError(f"shape {array.shape} does not match dims {dims!r}")
        if dims is not None:
            _validate_dims(array.shape, dims)
        _validate_text(unit, "unit")
        annotations = MappingProxyType({} if attrs is None else _normalize_attrs(attrs))
        object.__setattr__(self, "values", array)
        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "unit", unit)
        object.__setattr__(self, "attrs", annotations)


def _array(values: ArrayValues) -> NDArray[np.generic]:
    if isinstance(values, np.ndarray):
        array = np.asarray(values)
        dtype = array.dtype
        if dtype.metadata is not None or dtype.kind not in "biufcUS":
            raise ValueError(f"unsupported array dtype: {dtype}")
        if dtype.kind == "S":
            return np.char.decode(np.asarray(array, dtype=np.bytes_), "utf-8")
        return array
    if isinstance(values, list | tuple):
        if not values:
            return np.empty(0, dtype=np.float64)
        value_type = type(values[0])
        if any(type(value) is not value_type for value in values):
            raise ValueError("values must be a homogeneous one-dimensional sequence")
    else:
        value_type = type(values)
    dtype = _SCALAR_DTYPES.get(value_type)
    if dtype is None:
        raise ValueError(f"unsupported array value type: {value_type.__name__}")
    try:
        return np.asarray(values, dtype=dtype)
    except OverflowError as error:
        raise ValueError(f"array values do not fit {dtype}") from error


def _validate_dims(shape: tuple[int, ...], dims: tuple[str, ...]) -> None:
    sizes: dict[str, int] = {}
    for name, size in zip(dims, shape, strict=True):
        _validate_text(name, "dimension name")
        if not name:
            raise ValueError("dimension name must be nonempty")
        previous = sizes.setdefault(name, size)
        if previous != size:
            raise ValueError(f"dimension {name!r} has lengths {previous} and {size}")


def _validate_text(value: object, label: str) -> None:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{label} must be text without NUL")
    value.encode("utf-8")


def _normalize_attrs(
    attrs: Mapping[str, AttrValue],
) -> dict[str, AttrScalar | tuple[AttrScalar, ...]]:
    normalized: dict[str, AttrScalar | tuple[AttrScalar, ...]] = {}
    for key, value in attrs.items():
        _validate_text(key, "attribute name")
        if not key:
            raise ValueError("attribute name must be nonempty")
        if isinstance(value, Sequence) and not isinstance(
            value, str | bytes | bytearray
        ):
            items = tuple(_attr_scalar(key, item) for item in value)
            if items and any(type(item) is not type(items[0]) for item in items):
                raise ValueError(f"attribute {key!r} must be homogeneous")
            normalized[key] = items
        else:
            normalized[key] = _attr_scalar(key, value)
    return normalized


def _attr_scalar(key: str, value: object) -> AttrScalar:
    if not isinstance(value, _ATTR_TYPES) or type(value) not in _ATTR_TYPES:
        raise ValueError(f"attribute {key!r} must contain str, int, float or bool")
    if isinstance(value, str):
        _validate_text(value, f"attribute {key!r}")
    if type(value) is int and not -(2**63) <= value < 2**63:
        raise ValueError(f"attribute {key!r} does not fit int64")
    return value
