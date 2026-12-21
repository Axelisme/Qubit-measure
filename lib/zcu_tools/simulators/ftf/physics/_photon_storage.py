"""Exact FTF photon table keys."""

import json
from dataclasses import astuple, dataclass
from hashlib import sha256
from platform import machine
from struct import pack

import numpy as np
import scipy
from threadpoolctl import threadpool_info

from zcu_tools.simulate.photon_transitions import PhotonModel

from .model import JointModel
from .parameters import JointParameters, Resonator


@dataclass(frozen=True)
class PhotonPointKey:
    """Exact physical identity shared by memory tables and prefix checks."""

    parameters: JointParameters
    """Circuit inputs, including the retained dimensions and effective losses."""
    dc_flux: bytes
    """Three little-endian float64 DC flux coordinates in circuit order."""
    dc_projection: bytes
    """Fingerprint of the actual retained product-basis columns."""
    temperature_k: float
    """Bath temperature in kelvin."""
    resonators: tuple[Resonator, Resonator]
    """The two physical readout resonators in cavity index order."""


def photon_point_key(
    joint: JointModel, resonators: tuple[Resonator, Resonator]
) -> PhotonPointKey:
    """Identify one fixed DC model and its ordered pair of readout resonators.

    This uses the exact model values and the model's cached projection key; it
    does not build a bath, look up a table or access disk.
    """
    return PhotonPointKey(
        joint.parameters,
        joint.dc_flux.astype("<f8", copy=False).tobytes(),
        joint.dc_projection_key,
        joint.temperature_k,
        resonators,
    )


def _parameters(values: tuple[object, ...]) -> bytes:
    # Dataclass order fixes the layout. Preserve signed zeros, optional loss
    # channels and the exact binary value, even for integer-valued GHz inputs.
    result = bytearray()
    for value in values:
        if isinstance(value, tuple):
            result.extend(_parameters(value))
        elif value is None:
            result.extend(b"N")
        elif isinstance(value, (float, int, np.floating, np.integer)):
            result.extend(b"D" + pack("<d", float(value)))
        else:
            raise TypeError(f"unsupported photon parameter: {type(value)}")
    return bytes(result)


@dataclass(frozen=True)
class PhotonNumerics:
    """Settings that must match for two table levels to share numerical data."""

    grid_and_precision: tuple[float, ...]
    """Grid step, padding, upper limit, integration steps and dtype widths."""
    runtime: bytes
    """Canonical library versions, CPU and active BLAS configuration."""


def current_photon_runtime() -> bytes:
    """Encode the current CPU and NumPy, SciPy and BLAS numerical environment."""
    libraries = [
        {name: value for name, value in pool.items() if name != "filepath"}
        for pool in threadpool_info()
        if pool["user_api"] == "blas"
    ]
    return json.dumps(
        (machine(), np.__version__, scipy.__version__, libraries), sort_keys=True
    ).encode()


def table_key(
    joint: JointModel,
    model: PhotonModel,
    point: PhotonPointKey,
    cavity: int,
    tier: float,
    numerics: PhotonNumerics,
) -> bytes:
    """Fingerprint a table for its matching DC model, cavity, tier and numerics.

    Supply the matching physical key, cavity index 0 or 1, and the fixed
    photon tier. DC projection or bath errors propagate as for a direct build.
    """
    resonators = point.resonators
    _, vectors = joint.eigensystem(joint.dc_flux)
    key = sha256(numerics.runtime)
    key.update(point.dc_flux)
    key.update(point.dc_projection)
    key.update(
        _parameters(
            (
                astuple(point.parameters),
                point.temperature_k,
                astuple(resonators[0]),
                astuple(resonators[1]),
                cavity,
                tier,
                numerics.grid_and_precision,
            )
        )
    )
    for array in (
        model.energies_ghz,
        vectors,
        model.coupling_ghz,
        *(source.matrix_elements for source in model.sources),
        model.vacuum_rates_per_ns,
    ):
        dtype = array.dtype.newbyteorder("<")
        key.update(f"{dtype.str}:{array.shape}:".encode())
        key.update(array.astype(dtype, copy=False).tobytes())
    return key.digest()
