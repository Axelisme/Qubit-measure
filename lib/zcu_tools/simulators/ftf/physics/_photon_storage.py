"""Exact FTF photon table keys and bounded numeric NPZ records."""

import json
from dataclasses import astuple, dataclass, fields
from hashlib import sha256
from io import BytesIO
from math import prod
from platform import machine
from struct import pack
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np
import scipy
from numpy.lib.format import read_array_header_1_0, read_magic, write_array
from numpy.typing import NDArray
from threadpoolctl import threadpool_info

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
    energy, vectors = joint.eigensystem(joint.dc_flux)
    (coupling,) = joint.readout_couplings_ghz(
        resonators[cavity].charge_coefficients_ghz
    )
    sources = joint.dc_bath_sources(resonators)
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
        energy,
        vectors,
        vectors.conj().T @ coupling @ vectors,
        *(source.matrix_elements for source in sources),
        joint.readout_rates_per_ns(resonators),
    ):
        dtype = array.dtype.newbyteorder("<")
        key.update(f"{dtype.str}:{array.shape}:".encode())
        key.update(array.astype(dtype, copy=False).tobytes())
    return key.digest()


def _array[T: np.generic](
    archive: ZipFile, name: str, dtype: type[T], shape: tuple[int, ...] | None
) -> NDArray[T]:
    # Do not let an untrusted NPY shape allocate memory before checking the
    # actual byte count. Only the one-dimensional crossing count can vary.
    raw = archive.read(f"{name}.npy")
    stream = BytesIO(raw)
    if read_magic(stream) != (1, 0):
        raise ValueError("unexpected NPY version")
    dimensions, fortran, kind = read_array_header_1_0(stream)
    if fortran or kind != np.dtype(dtype).newbyteorder("<"):
        raise ValueError("unexpected photon column format")
    if shape is None:
        if len(dimensions) != 1:
            raise ValueError("expected a vector of crossing indices")
    elif dimensions != shape:
        raise ValueError("unexpected photon column dimensions")
    if prod(dimensions) * kind.itemsize != len(raw) - stream.tell():
        raise ValueError("inconsistent photon column byte count")
    result = np.frombuffer(raw, dtype=kind, offset=stream.tell()).reshape(dimensions)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite photon column")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PhotonArrays:
    """Numeric-only snapshot for one cavity, in increasing photon grid order.

    grid: padded mean photons, starting at zero. decay: nonnegative extra
    rates per ns [node, source, target]. left/right: ordered DC state pairs,
    one per crossing. centers, gaps, slopes: positive crossing photons, GHz,
    and GHz per photon. values/modes: drive eigenvalues in GHz and unitary
    eigenvectors in columns. quasi/vectors: final Floquet branch GHz and
    corresponding normalized columns for resuming the sweep.
    """

    grid: NDArray[np.float64]
    decay: NDArray[np.float32]
    left: NDArray[np.intp]
    right: NDArray[np.intp]
    centers: NDArray[np.float64]
    gaps: NDArray[np.float64]
    slopes: NDArray[np.float64]
    values: NDArray[np.float64]
    modes: NDArray[np.complex128]
    quasi: NDArray[np.float64]
    vectors: NDArray[np.complex128]

    def encode(self) -> bytes:
        """Return an uncompressed NPZ of these numeric columns in little endian."""
        stream = BytesIO()
        with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
            for name, array in vars(self).items():
                column = np.ascontiguousarray(
                    array, dtype=array.dtype.newbyteorder("<")
                )
                with archive.open(f"{name}.npy", "w") as output:
                    write_array(output, column, version=(1, 0), allow_pickle=False)
        return stream.getvalue()

    @classmethod
    def decode(
        cls, payload: bytes, grid: NDArray[np.float64], states: int, frequency: float
    ) -> "PhotonArrays | None":
        """Restore read-only arrays or return None for a malformed snapshot.

        The store bounds payload bytes. Supply the exact expected photon grid,
        retained state count and bare frequency in GHz for the current key.
        """
        try:
            with ZipFile(BytesIO(payload)) as archive:
                members = archive.infolist()
                expected = {f"{field.name}.npy" for field in fields(cls)}
                if len(members) != len(expected) or set(archive.namelist()) != expected:
                    return None
                if any(
                    item.compress_type != ZIP_STORED or item.flag_bits & 1
                    for item in members
                ):
                    return None
                if sum(item.file_size for item in members) > len(payload):
                    return None
                data = cls._read(archive, len(grid), states)
        except (
            BadZipFile,
            EOFError,
            ValueError,
            OSError,
            NotImplementedError,
            OverflowError,
        ):
            return None
        if not np.array_equal(data.grid, grid) or not data._valid(states, frequency):
            return None
        return data

    @classmethod
    def _read(cls, archive: ZipFile, nodes: int, states: int) -> "PhotonArrays":
        left = _array(archive, "left", np.intp, None)
        return cls(
            _array(archive, "grid", np.float64, (nodes,)),
            _array(archive, "decay", np.float32, (nodes, states, states)),
            left,
            _array(archive, "right", np.intp, left.shape),
            _array(archive, "centers", np.float64, left.shape),
            _array(archive, "gaps", np.float64, left.shape),
            _array(archive, "slopes", np.float64, left.shape),
            _array(archive, "values", np.float64, (states,)),
            _array(archive, "modes", np.complex128, (states, states)),
            _array(archive, "quasi", np.float64, (states,)),
            _array(archive, "vectors", np.complex128, (states, states)),
        )

    def _valid(self, states: int, frequency: float) -> bool:
        pairs = (self.left >= 0) & (self.left < self.right) & (self.right < states)
        crossings = (
            (self.centers > 0)
            & (self.centers <= self.grid[-1])
            & (self.gaps > 0)
            & (self.slopes > 0)
        )
        return bool(
            pairs.all()
            and crossings.all()
            and np.all(self.decay >= 0)
            and not self.decay[0].any()
            and not self.decay.diagonal(axis1=1, axis2=2).any()
            and np.all(np.abs(self.quasi) <= frequency / 2)
            and np.all(np.diff(self.values) >= 0)
            and np.allclose(
                self.modes.conj().T @ self.modes, np.eye(states), rtol=0, atol=1e-10
            )
            and np.allclose(np.linalg.norm(self.vectors, axis=0), 1, rtol=0, atol=1e-10)
        )
