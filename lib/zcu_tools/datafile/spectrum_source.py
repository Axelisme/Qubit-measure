"""Decode a spectrum file using its declared HDF5 format."""

from pathlib import Path

import h5py

from .container import Container, load
from .labber_reader import load_labber_data
from .models import LabberData


# ADR-0072: choose the file codec here; spectrum-axis semantics belong to analysis.
def read_spectrum_source(filepath: str) -> Container | LabberData:
    """Read a Native 4 spectrum or Labber log at the exact path.

    A Native header requires major 4. Return the complete container, including
    coordinates and arrays unrelated to the spectrum. Selection and projection
    belong to analysis. Invalid Native content raises FormatError, never a
    fallback to Labber. Unknown headers use the Labber reader; I/O errors propagate.
    """
    with h5py.File(filepath, "r") as handle:
        native = handle.attrs.get("format") == "zcu.container"
    if not native:
        return load_labber_data(filepath)
    return load(Path(filepath))
