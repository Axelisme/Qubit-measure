"""HDF5 wire representation of a major-4 DataArray."""

from collections.abc import Mapping

import h5py as h5
import numpy as np

from .container_models import Axis, DataArraySchema, FormatError, Variable
from .container_nodes import name_segment, text_attr, validate_variable, write_array
from .data_array import (
    AttrScalar,
    AttrValue,
    DataArray,
    validate_array_dtype,
    validate_dims,
)
from .native_nodes import known_node


def variable_from_array(
    arrays: Mapping[str, DataArray], name: str, *, index_missing: bool = False
) -> Variable:
    """Attach ordered, same-name 1-D coordinates to a validated numeric array.

    Borrow values and units. Missing coordinates raise ValueError unless
    index_missing requests zero-based indices. A non-vector or misaligned
    coordinate raises ValueError even then. Duplicate axis names and nonnumeric
    coordinates or values raise ValueError. An unknown array raises KeyError.
    """
    array = arrays[name]
    dims = (name,) if array.dims is None else array.dims
    axes: list[Axis] = []
    for dim, size in zip(dims, array.values.shape, strict=True):
        coordinate = arrays.get(dim)
        if coordinate is None and index_missing:
            axes.append(Axis(dim, "", np.arange(size)))
        elif coordinate is None or coordinate.dims not in (None, (dim,)):
            raise ValueError(f"{name!r} needs a one-dimensional coordinate for {dim!r}")
        else:
            axes.append(Axis(dim, coordinate.unit, coordinate.values))
    variable = Variable(array.values, tuple(axes), array.unit)
    validate_variable(variable)
    return variable


def validate_data_arrays(arrays: Mapping[str, object]) -> None:
    """Check dataset names, ranks and shared named lengths without opening a file.

    Omitted dims resolve to (key,). Invalid names or conflicting axis lengths
    raise ValueError. Values and units are not interpreted.
    """
    dimensions: dict[str, tuple[str, int]] = {}
    for name, array in arrays.items():
        name_segment(name)
        if not isinstance(array, DataArray):
            raise ValueError(f"/vars/{name}: expected DataArray")
        _register_dimensions(dimensions, name, array.values.shape, _dims(name, array))


def _register_dimensions(
    dimensions: dict[str, tuple[str, int]],
    name: str,
    shape: tuple[int, ...],
    dims: tuple[str, ...],
) -> None:
    validate_dims(shape, dims)
    for dim, size in zip(dims, shape, strict=True):
        first, expected = dimensions.setdefault(dim, (name, size))
        if size != expected:
            raise ValueError(
                f"dimension {dim!r}: /vars/{first} has length {expected}, "
                f"/vars/{name} has length {size}"
            )


def write_data_array(group: h5.Group, name: str, array: DataArray) -> None:
    """Write a validated standalone dataset with dims, unit and prefixed attributes."""
    utf8 = h5.string_dtype("utf-8")
    if array.values.dtype.kind == "U":
        dataset = write_array(group, name, array.values.astype(object), dtype=utf8)
    else:
        dataset = write_array(group, name, array.values)
    attrs = dataset.attrs
    for key in tuple(attrs):
        if key.startswith("attrs."):
            del attrs[key]
    attrs.create("dims", np.asarray(_dims(name, array), dtype=object), dtype=utf8)
    attrs["unit"] = array.unit
    for key, value in array.attrs.items():
        _write_annotation(attrs, f"attrs.{key}", value)


def _array_dataset(group: h5.Group, name: str) -> h5.Dataset:
    location = f"{group.name}/{name}"
    dataset = known_node(group, name)
    if not isinstance(dataset, h5.Dataset) or dataset.shape is None:
        raise FormatError(
            f"{location}: expected dataset with a scalar or simple dataspace"
        )
    if dataset.is_virtual or dataset.external:
        raise FormatError(f"{location}: external dataset storage is not allowed")
    if h5.check_string_dtype(dataset.dtype) is None:
        validate_array_dtype(dataset.dtype)
    return dataset


def inspect_data_arrays(
    group: h5.Group, names: tuple[str, ...]
) -> dict[str, DataArraySchema]:
    """Read local dataset declarations without decoding values or annotations.

    Missing datasets and inconsistent dimensions raise ValueError. I/O errors
    propagate.
    """
    dimensions: dict[str, tuple[str, int]] = {}
    schemas: dict[str, DataArraySchema] = {}
    for name in names:
        dataset = _array_dataset(group, name)
        dims = _read_dims(dataset)
        _register_dimensions(dimensions, name, dataset.shape, dims)
        schemas[name] = DataArraySchema(
            dataset.shape, dims, dataset.dtype, text_attr(dataset, "unit")
        )
    return schemas


def read_data_array(group: h5.Group, name: str) -> DataArray:
    """Detach one local dataset and validate its required declarations and values."""
    dataset = _array_dataset(group, name)
    try:
        dims = _read_dims(dataset)
        unit = text_attr(dataset, "unit")
        attrs = {
            key.removeprefix("attrs."): _read_annotation(dataset.attrs[key], key)
            for key in dataset.attrs
            if key.startswith("attrs.")
        }
        if h5.check_string_dtype(dataset.dtype) is not None:
            values = np.asarray(dataset.asstr(encoding="utf-8")[()], dtype=np.str_)
        else:
            values = np.asarray(dataset[()], dtype=dataset.dtype)
        return DataArray(values, dims=dims, unit=unit, attrs=attrs)
    except (ValueError, TypeError, RuntimeError) as error:
        raise FormatError(f"{group.name}/{name}: {error}") from error


def _dims(name: str, array: DataArray) -> tuple[str, ...]:
    return (name,) if array.dims is None else array.dims


def _write_annotation(
    attrs: h5.AttributeManager, key: str, value: AttrScalar | tuple[AttrScalar, ...]
) -> None:
    if isinstance(value, tuple) and not value:
        dtype = np.dtype(np.uint8)
    else:
        scalar = value[0] if isinstance(value, tuple) else value
        if isinstance(scalar, str):
            dtype = h5.string_dtype("utf-8")
        else:
            dtype = np.dtype(np.int64 if type(scalar) is int else type(scalar))
    attrs.create(key, np.asarray(value, dtype=dtype), dtype=dtype)


def _read_dims(dataset: h5.Dataset) -> tuple[str, ...]:
    raw = dataset.attrs.get("dims")
    if not isinstance(raw, np.ndarray) or raw.ndim != 1:
        raise FormatError("dims: expected a one-dimensional UTF-8 attribute")
    if h5.check_string_dtype(raw.dtype) is None and raw.dtype.kind != "O":
        raise FormatError("dims: expected a one-dimensional UTF-8 attribute")
    dims: list[str] = []
    for item in raw:
        if isinstance(item, bytes):
            item = item.decode("utf-8")
        if not isinstance(item, str):
            raise FormatError("dims: expected a one-dimensional UTF-8 attribute")
        dims.append(item)
    return tuple(dims)


def _read_annotation(value: object, key: str) -> AttrValue:
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise FormatError(f"{key}: expected a scalar or one-dimensional attribute")
        return tuple(_read_scalar(item, key) for item in value)
    return _read_scalar(value, key)


def _read_scalar(value: object, key: str) -> AttrScalar:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str | int | float | bool):
        raise FormatError(f"{key}: unsupported attribute type")
    return value
