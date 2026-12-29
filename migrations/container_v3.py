"""Read historical attached-axis containers for offline conversions only."""

from pathlib import Path

import h5py as h5
from zcu_tools.datafile import FormatError, JsonObject
from zcu_tools.datafile.container_nodes import find_doc, name_segment, root_attrs
from zcu_tools.datafile.native_nodes import known_group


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
