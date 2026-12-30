"""HDF5 primitives and validation for Native containers and Labber channels."""

from __future__ import annotations

import json
import re
from uuid import uuid4

import h5py as h5
import numpy as np
from pydantic import TypeAdapter

from .container_models import (
    ContainerAttrs,
    FormatError,
    JsonObject,
    JsonScalar,
    Variable,
)
from .container_references import retarget_references
from .native_nodes import known_node

_JSON = TypeAdapter(JsonObject)
_SCALAR = TypeAdapter(JsonScalar)
_RESERVED = {"format", "format_version", "producer", "kind"}


def name_segment(name: str) -> None:
    """Raise ValueError unless name is a nonempty HDF5 path segment."""
    if not name or name in {".", ".."} or "/" in name or "\0" in name:
        raise ValueError(f"invalid name: {name!r}")


def version_minor(version: str, major: int) -> int:
    """Validate major.minor and return its minor, raising FormatError otherwise."""
    match = re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version)
    if match is None or int(match[1]) != major:
        raise FormatError(
            f"unsupported format_version {version!r}; expected major {major}"
        )
    return int(match[2])


def json_text(value: JsonObject) -> str:
    """Encode a strict finite JSON object without I/O or changing the input.

    Reject invalid JSON types and NaN/Infinity at any depth with ValueError.
    Callers may use this to preflight documents before creating output paths.
    """
    _JSON.validate_python(value, strict=True)
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def read_doc(node: h5.Group, name: str) -> JsonObject:
    """Read a required local UTF-8 scalar JSON object or raise FormatError."""
    document = find_doc(node, name)
    if document is None:
        raise FormatError(f"{node.name}/{name}: expected scalar JSON dataset")
    return document


def find_doc(node: h5.Group, name: str) -> JsonObject | None:
    """Read a local UTF-8 scalar JSON object; missing/dangling names give None.

    Invalid datasets and external links raise instead of looking like missing
    documents.
    """
    dataset = known_node(node, name)
    if dataset is None:
        return None
    if not isinstance(dataset, h5.Dataset) or dataset.shape != ():
        raise FormatError(f"{node.name}/{name}: expected scalar JSON dataset")
    try:
        text = dataset.asstr()[()]
        if not isinstance(text, str):
            raise FormatError(f"{dataset.name}: expected JSON text")
        value = _JSON.validate_json(text, strict=True)
        json_text(value)
    except (ValueError, TypeError) as error:
        raise FormatError(f"{dataset.name}: invalid finite JSON: {error}") from error
    return value


def write_doc(node: h5.Group, name: str, value: JsonObject) -> None:
    """Replace the whole named document after validating its finite JSON."""
    name_segment(name)
    text = json_text(value)
    dataset = known_node(node, name)
    if isinstance(dataset, h5.Dataset) and dataset.dtype == h5.string_dtype("utf-8"):
        dataset[()] = text
        return
    attributes = {} if dataset is None else dict(dataset.attrs)
    if name in node:
        del node[name]
    dataset = node.create_dataset(name, data=text, dtype=h5.string_dtype("utf-8"))
    dataset.attrs.update(attributes)


def text_attr(node: h5.Group | h5.Dataset, name: str) -> str:
    """Read a UTF-8 string attribute; missing/nontext attributes raise FormatError."""
    value = node.attrs.get(name)
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        raise FormatError(f"{node.name}: {name}: expected text attribute")
    return value


def root_attrs(file: h5.File, *, major: int) -> ContainerAttrs:
    """Read a header of the selected major and finite scalar extensions."""
    if text_attr(file, "format") != "zcu.container":
        raise FormatError("expected format zcu.container")
    version = text_attr(file, "format_version")
    version_minor(version, major)
    extra: dict[str, JsonScalar] = {}
    attributes = file.attrs
    for key in attributes:
        if key in _RESERVED:
            continue
        value = attributes[key]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, h5.Empty):
            value = None
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        scalar = _SCALAR.validate_python(value, strict=True)
        json.dumps(scalar, allow_nan=False)
        extra[key] = scalar
    return ContainerAttrs(
        version,
        text_attr(file, "producer"),
        text_attr(file, "kind") if "kind" in file.attrs else None,
        extra,
    )


def write_attrs(file: h5.File, attrs: ContainerAttrs, *, major: int) -> None:
    """Write a header of the selected major, refusing reserved extra keys."""
    version_minor(attrs.format_version, major)
    file.attrs.update(
        format="zcu.container",
        format_version=attrs.format_version,
        producer=attrs.producer,
    )
    if attrs.kind is not None:
        file.attrs["kind"] = attrs.kind
    for key, value in attrs.extra.items():
        if "\0" in key:
            raise FormatError("root attribute name contains NUL")
        if key in _RESERVED:
            raise FormatError(f"reserved root attribute: {key}")
        scalar = _SCALAR.validate_python(value, strict=True)
        json.dumps(scalar, allow_nan=False)
        file.attrs[key] = h5.Empty("f") if scalar is None else scalar


def validate_variable(variable: Variable) -> None:
    """Check the current structure of one Variable without I/O or mutation.

    Values and axis coordinates must have numeric dtypes. The values' rank
    must match the number of axes; a scalar has none. Each axis must have a
    legal, unique path-segment name and a 1D coordinate of the matching length.
    Violations raise ValueError. This does not check a container or variable key,
    a Labber grid, units, finiteness, or the meaning of the values. Passing
    does not guarantee that a later save or a mutated array is valid.
    """
    shape = variable.values.shape
    if variable.values.dtype.kind not in "iufc":
        raise ValueError("variable dtype must be numeric")
    if len(shape) != len(variable.axes):
        raise ValueError("variable shape must match axes")
    names: set[str] = set()
    for size, axis in zip(shape, variable.axes, strict=True):
        name_segment(axis.name)
        if axis.name in names:
            raise ValueError(f"duplicate axis name: {axis.name}")
        names.add(axis.name)
        if axis.values.ndim != 1 or axis.values.shape[0] != size:
            raise ValueError(f"{axis.name}: axis shape does not match variable shape")
        if axis.values.dtype.kind not in "iufc":
            raise ValueError(f"{axis.name}: axis dtype must be numeric")


def write_array(
    group: h5.Group, name: str, array: np.ndarray, *, dtype: np.dtype | None = None
) -> h5.Dataset:
    """Store values, keeping same-shape dataset references and existing attributes."""
    expected_dtype = array.dtype if dtype is None else dtype
    dataset = known_node(group, name)
    if (
        isinstance(dataset, h5.Dataset)
        and dataset.shape == array.shape
        and dataset.dtype == expected_dtype
        and (dtype is None or dataset.dtype.metadata == expected_dtype.metadata)
    ):
        dataset[()] = array
        return dataset
    if isinstance(dataset, h5.Dataset) and dataset.shape == array.shape:
        # HDF5 dtype is immutable. Keep the old object live until refs move.
        temporary = f".{name}-{uuid4().hex}"
        replacement = group.create_dataset(temporary, data=array, dtype=dtype)
        replacement.attrs.update(dataset.attrs)
        retarget_references(dataset, replacement)
        del group[name]
        group.move(temporary, name)
        return replacement
    if name in group:
        del group[name]
    return group.create_dataset(name, data=array, dtype=dtype)
