"""Decode a spectrum file using its declared HDF5 format."""

from pathlib import Path

import h5py

from .container import load
from .container_models import Container
from .labber_reader import load_labber_data
from .models import LabberData


# ADR-0072: choose the file codec here; spectrum-axis semantics belong to analysis.
def read_spectrum_source(filepath: str) -> Container | LabberData:
    """Read an exact native Container or Labber log, using its declared header.

    Native content and metadata stay together in one detached Container. A
    declared container never falls back to a Labber parser after validation
    failure. Unknown headers use the Labber reader; I/O errors propagate.
    """
    with h5py.File(filepath, "r") as handle:
        native = handle.attrs.get("format") == "zcu.container"
    return load(Path(filepath)) if native else load_labber_data(filepath)
