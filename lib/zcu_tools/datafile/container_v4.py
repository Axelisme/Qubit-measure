"""Explicit native major-4 container I/O."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import h5py as h5

from .container import atomic_container_write, copy_group, node_names, read_container_v3
from .container_models import (
    Container,
    ContainerAttrs,
    FormatError,
    GroupSource,
    JsonObject,
)
from .container_nodes import (
    json_text,
    name_segment,
    read_doc,
    root_attrs,
    version_minor,
    write_attrs,
    write_doc,
)
from .data_array import DataArray
from .data_array_nodes import (
    read_data_array,
    validate_data_arrays,
    write_data_array,
)
from .native_nodes import known_group


@dataclass(frozen=True)
class ContainerV4:
    """Detached native major-4 contents, with no experiment-specific semantics.

    vars maps dataset names to DataArray. docs maps names to finite JSON
    objects. groups maps names to opaque HDF5 subtrees. attrs describes the
    root header; use ContainerAttrs("4.0", producer, kind, extra) for new files.
    """

    vars: Mapping[str, DataArray]
    docs: Mapping[str, JsonObject]
    groups: Mapping[str, GroupSource]
    attrs: ContainerAttrs


@dataclass(frozen=True)
class _DetachedContainerV4(ContainerV4):
    image: bytes = field(repr=False, compare=False)


def save_v4(path: Path, container: ContainerV4, *, replace: bool = False) -> None:
    """Atomically write major 4 at the exact path without interpreting data.

    Namespace keys must be nonempty path segments other than '.' or '..',
    without '/' or NUL. Same-named dimensions must have equal lengths; the
    writer does not compare values of distinct datasets or convert units.
    Invalid content raises ValueError. I/O errors propagate. Existing paths
    raise FileExistsError unless caller opts in with replace=True. Failed
    writes preserve the destination and remove staging files; success does
    not guarantee power-loss durability. References to datasets whose shape
    changes are not guaranteed to remain valid.
    """
    path = Path(path)
    if not replace and path.exists():
        raise FileExistsError(path)
    version_minor(container.attrs.format_version, 4)
    for namespace in (container.docs, container.groups):
        for name in namespace:
            name_segment(name)
    validate_data_arrays(container.vars)
    for document in container.docs.values():
        json_text(document)
    image = container.image if isinstance(container, _DetachedContainerV4) else b""
    atomic_container_write(
        path,
        lambda file: _write_contents(file, container, image),
        replace=replace,
        image=image,
    )


def _write_contents(file: h5.File, container: ContainerV4, image: bytes) -> None:
    for key in tuple(file.attrs):
        del file.attrs[key]
    write_attrs(file, container.attrs, major=4)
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
    for name, array in container.vars.items():
        write_data_array(variables, name, array)
    for name, document in container.docs.items():
        write_doc(documents, name, document)
    for name, source in container.groups.items():
        if image and source == GroupSource(image, f"/groups/{name}"):
            continue
        if name in opaque:
            del opaque[name]
        copy_group(opaque, name, source)


def load_native(path: Path) -> Container | ContainerV4:
    """Read one major-3 or major-4 container, selecting by format_version only.

    Return detached content as in load or load_v4. Unknown majors or invalid
    content raise path-qualified FormatError without retrying another decoder.
    File I/O errors propagate.
    """
    with h5.File(path, "r") as file:
        try:
            attrs = root_attrs(file, major="3-or-4")
            if attrs.format_version.startswith("3."):
                return read_container_v3(file, attrs)
            return _read_container_v4(file, attrs)
        except ValueError as error:
            raise FormatError(f"{path}: {error}") from error


def load_v4(path: Path) -> ContainerV4:
    """Read and close a major-4 file, retaining its version and named content.

    path is the exact path; values, JSON objects and opaque group sources are
    detached. Same-major future minors are accepted. The header selects the
    format, never the shape of /vars. Invalid content raises path-qualified
    FormatError. File I/O errors propagate.
    """
    with h5.File(path, "r") as file:
        try:
            attrs = root_attrs(file, major=4)
            return _read_container_v4(file, attrs)
        except ValueError as error:
            raise FormatError(f"{path}: {error}") from error


def _read_container_v4(file: h5.File, attrs: ContainerAttrs) -> ContainerV4:
    """Detach a file after validating its major-4 header; invalid nodes raise ValueError."""
    variables = known_group(file, "vars")
    documents = known_group(file, "docs")
    opaque = known_group(file, "groups")
    arrays = {name: read_data_array(variables, name) for name in node_names(variables)}
    validate_data_arrays(arrays)
    docs = {name: read_doc(documents, name) for name in node_names(documents)}
    group_names = node_names(opaque)
    image = file.id.get_file_image() if group_names else b""
    groups = {name: GroupSource(image, f"/groups/{name}") for name in group_names}
    return _DetachedContainerV4(arrays, docs, groups, attrs, image)
