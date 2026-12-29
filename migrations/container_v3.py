"""Offline I/O for historical Native major-3 containers with attached axes."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import h5py as h5
import numpy as np
from zcu_tools.datafile import (
    Axis,
    ContainerAttrs,
    FormatError,
    GroupSource,
    JsonObject,
    Variable,
)
from zcu_tools.datafile.container import atomic_container_write, copy_group, node_names
from zcu_tools.datafile.container_models import Container
from zcu_tools.datafile.container_nodes import (
    find_doc,
    json_text,
    name_segment,
    root_attrs,
    text_attr,
    validate_variable,
    write_array,
    write_attrs,
    write_doc,
)
from zcu_tools.datafile.container_nodes import (
    read_doc as read_document,
)
from zcu_tools.datafile.native_nodes import known_group, known_node


@dataclass(frozen=True)
class _DetachedContainer(Container):
    """Retain the object graph across edits, including dataclasses.replace."""

    image: bytes = field(repr=False, compare=False)


def save(path: Path, container: Container, *, replace: bool = False) -> None:
    """Write a container to exactly path through a same-directory temporary file.

    container.vars use NumPy axis order; docs contain strict finite JSON objects;
    groups copy opaque HDF5 subtrees. Names are nonempty path segments excluding
    '.', '..', slash and NUL. container.attrs preserves major-3 forward minors,
    producer/kind and finite scalar extensions. New callers specify version 3.0;
    load returns the same value type, ready for a lossless rewrite.
    Existing paths raise FileExistsError unless replace=True. Publication is
    atomic, not a cross-file transaction or power-loss guarantee. Failed writes
    preserve the destination and remove temporary files. Invalid input raises
    ValueError (FormatError for malformed headers); I/O errors propagate.
    References in groups to reshaped variables are not guaranteed to remain valid.
    """
    path = Path(path)
    if not replace and path.exists():
        raise FileExistsError(path)
    _validate_contents(container.vars, container.docs, container.groups)
    image = container.image if isinstance(container, _DetachedContainer) else b""
    atomic_container_write(
        path,
        lambda file: _write_contents(file, container, image),
        replace=replace,
        image=image,
    )


def _write_contents(file: h5.File, container: Container, image: bytes) -> None:
    # Editing the detached graph keeps references attached to canonical objects.
    for key in tuple(file.attrs):
        del file.attrs[key]
    write_attrs(file, container.attrs, major=3)
    variables = file.require_group("vars")
    documents = file.require_group("docs")
    opaque = file.require_group("groups")
    for namespace, contents in (
        (variables, container.vars),
        (documents, container.docs),
        (opaque, container.groups),
    ):
        for name in tuple(namespace):
            if name not in contents:
                del namespace[name]
    for name, variable in container.vars.items():
        _write_variable(variables.require_group(name), variable)
    for name, doc in container.docs.items():
        write_doc(documents, name, doc)
    for name, source in container.groups.items():
        if image and source == GroupSource(image, f"/groups/{name}"):
            continue
        if name in opaque:
            del opaque[name]
        copy_group(opaque, name, source)


def _validate_contents(
    variables: Mapping[str, Variable],
    docs: Mapping[str, JsonObject],
    groups: Mapping[str, GroupSource],
) -> None:
    """Validate all names and in-memory content before creating the output file."""
    for namespace in (variables, docs, groups):
        for name in namespace:
            name_segment(name)
    for variable in variables.values():
        validate_variable(variable)
    for value in docs.values():
        json_text(value)


def load(path: Path) -> Container:
    """Read and close a major-3 container.

    All arrays/docs are detached, and opaque groups retain a detached file image.
    Unknown named content is retained. Known nodes must be local, never external
    links. Same-major future minors are accepted.
    Malformed content raises path-qualified FormatError; I/O errors propagate.
    """
    with h5.File(path, "r") as file:
        try:
            attrs = root_attrs(file, major=3)
            return _read_container(file, attrs)
        except ValueError as error:
            raise FormatError(f"{path}: {error}") from error


def _read_container(file: h5.File, attrs: ContainerAttrs) -> Container:
    """Detach a file after validating its major-3 header; invalid nodes raise ValueError."""
    variables = known_group(file, "vars")
    documents = known_group(file, "docs")
    opaque = known_group(file, "groups")
    result: dict[str, Variable] = {}
    for name in node_names(variables):
        name_segment(name)
        result[name] = _read_variable(known_group(variables, name))
    docs = {}
    for name in node_names(documents):
        name_segment(name)
        docs[name] = read_document(documents, name)
    image = file.id.get_file_image()
    groups = {}
    for name in node_names(opaque):
        name_segment(name)
        groups[name] = GroupSource(image, f"/groups/{name}")
    return _DetachedContainer(result, docs, groups, attrs, image)


# ADR-0080: Select one variable without validating the rest of the container.
def read_variable(path: Path, name: str) -> Variable:
    """Read a named major-3 variable with detached values, coordinates and units.

    path is the exact container path. name is a nonempty path segment excluding
    '.', '..', slash and NUL; invalid names raise ValueError before I/O. Only the
    header, vars group and selected variable are validated. Success does not
    imply load will work. Missing names raise KeyError naming the path and name.
    Malformed headers, ancestors or selected nodes (including invalid links)
    raise path-qualified FormatError. File I/O errors propagate.
    """
    name_segment(name)
    with h5.File(path, "r") as file:
        try:
            root_attrs(file, major=3)
            variables = known_group(file, "vars")
            if variables.get(name, getlink=True) is None:
                raise KeyError(f"{path}: variable {name!r} not found")
            return _read_variable(known_group(variables, name))
        except (ValueError, TypeError, RuntimeError) as error:
            raise FormatError(f"{path}: /vars/{name}: {error}") from error


def read_doc(path: Path, name: str) -> JsonObject:
    """Read one historical JSON object without requiring valid variables.

    A missing document raises KeyError. Invalid names raise ValueError;
    bad headers, groups or documents raise FormatError. I/O errors propagate.
    """
    name_segment(name)
    with h5.File(path, "r") as file:
        try:
            root_attrs(file, major=3)
            document = find_doc(known_group(file, "docs"), name)
        except ValueError as error:
            raise FormatError(f"{path}: {error}") from error
    if document is None:
        raise KeyError(f"{path}: document {name!r} not found")
    return document


def _write_axes(group: h5.Group, values: h5.Dataset, axes: tuple[Axis, ...]) -> None:
    """Write axis coordinates/units and attach their scales in NumPy order.

    group is the variable's axes namespace. values has no attached scales yet.
    """
    for index, axis in enumerate(axes):
        dataset = write_array(group, axis.name, axis.values)
        dataset.attrs["unit"] = axis.unit
        dataset.make_scale(axis.name)
        values.dims[index].attach_scale(dataset)


def _write_variable(group: h5.Group, variable: Variable) -> None:
    """Update a validated variable, retaining unchanged-shape/dtype datasets."""
    old_values = known_node(group, "values")
    if isinstance(old_values, h5.Dataset):
        for dimension in old_values.dims:
            for scale in tuple(dimension.values()):
                dimension.detach_scale(scale)
    values = write_array(group, "values", variable.values)
    values.attrs["unit"] = variable.unit
    axes = group.require_group("axes")
    names = {axis.name for axis in variable.axes}
    for name in tuple(axes):
        if name not in names:
            del axes[name]
    _write_axes(axes, values, variable.axes)


def _read_variable(group: h5.Group) -> Variable:
    """Detach one numeric array and its dimension scales."""
    values = known_node(group, "values")
    if (
        not isinstance(values, h5.Dataset)
        or values.shape is None
        or values.dtype.kind not in "iufc"
    ):
        raise FormatError(f"{group.name}: missing numeric values dataset")
    axes: list[Axis] = []
    for index, size in enumerate(values.shape):
        scales = list(values.dims[index].values())
        if len(scales) != 1:
            raise FormatError(f"{values.name}: expected one scale per dimension")
        scale = scales[0]
        if scale.name is None:
            raise FormatError(f"{values.name}: unnamed axis")
        name = scale.name.rsplit("/", 1)[-1]
        name_segment(name)
        if (
            scale.file.id != group.file.id
            or scale.shape != (size,)
            or scale.dtype.kind not in "iufc"
        ):
            raise FormatError(f"{values.name}: invalid axis shape or dtype")
        axes.append(
            Axis(
                name,
                text_attr(scale, "unit"),
                np.asarray(scale[()]),
            )
        )
    if len({axis.name for axis in axes}) != len(axes):
        raise FormatError(f"{values.name}: duplicate axis names")
    return Variable(np.asarray(values[()]), tuple(axes), text_attr(values, "unit"))
