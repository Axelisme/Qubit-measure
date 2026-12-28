"""Decode a spectrum file using its declared HDF5 format."""

from pathlib import Path

import h5py

from .container_models import Container
from .container_v4 import load_native
from .data_array_nodes import variable_from_array
from .labber_reader import load_labber_data
from .models import LabberData


# ADR-0072: choose the file codec here; spectrum-axis semantics belong to analysis.
def read_spectrum_source(filepath: str) -> Container | LabberData:
    """Read an exact native Container or Labber log, using its declared header.

    Major 3 returns the detached Container. Major 4 returns a read-only view
    of numeric signals with explicit coordinate vectors and the original docs,
    groups and header. No coordinates are inferred. No accessible signal raises
    ValueError. A declared container never falls back to Labber after validation
    failure. Unknown headers use the Labber reader; I/O errors propagate.
    """
    with h5py.File(filepath, "r") as handle:
        native = handle.attrs.get("format") == "zcu.container"
    if not native:
        return load_labber_data(filepath)
    stored = load_native(Path(filepath))
    if isinstance(stored, Container):
        return stored
    variables = {}
    for name, array in stored.vars.items():
        if (
            not array.dims
            or array.dims == (name,)
            or array.values.dtype.kind not in "iufc"
        ):
            continue
        try:
            variables[name] = variable_from_array(stored.vars, name)
        except ValueError:
            # A separate diagnostic grid need not have physical coordinates.
            continue
    if not variables:
        raise ValueError(
            f"{filepath}: no numeric signal with explicit coordinate vectors"
        )
    return Container(variables, stored.docs, stored.groups, stored.attrs)
