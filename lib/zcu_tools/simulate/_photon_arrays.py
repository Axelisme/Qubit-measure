"""Bounded numeric NPZ snapshots for photon transition tables."""

from dataclasses import dataclass, fields
from io import BytesIO
from math import prod
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np
from numpy.lib.format import read_array_header_1_0, read_magic, write_array
from numpy.typing import NDArray


def _array[T: np.generic](
    archive: ZipFile, name: str, dtype: type[T], shape: tuple[int, ...] | None
) -> NDArray[T]:
    # Do not let an untrusted NPY shape allocate memory before checking the
    # actual byte count. Only the grid length and crossing count can vary.
    raw = archive.read(f"{name}.npy")
    stream = BytesIO(raw)
    if read_magic(stream) != (1, 0):
        raise ValueError("unexpected NPY version")
    dimensions, fortran, kind = read_array_header_1_0(stream)
    if fortran or kind != np.dtype(dtype).newbyteorder("<"):
        raise ValueError("unexpected photon column format")
    if shape is None:
        if len(dimensions) != 1:
            raise ValueError("expected a vector of nodes or crossings")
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

    grid: mean photons per node, starting at zero. decay: nonnegative extra
    rates per ns [node, source, target]. Each crossing has one entry in node
    (the node ending its grid interval, nondecreasing), left/right (its ordered
    DC state pair), centers, gaps and slopes (positive photons, GHz and GHz per
    photon). values/modes: drive eigenvalues in GHz and unitary
    eigenvectors in columns. quasi/vectors: final Floquet branch GHz and
    corresponding normalized columns for resuming the sweep.
    """

    grid: NDArray[np.float64]
    decay: NDArray[np.float32]
    node: NDArray[np.intp]
    left: NDArray[np.intp]
    right: NDArray[np.intp]
    centers: NDArray[np.float64]
    gaps: NDArray[np.float64]
    slopes: NDArray[np.float64]
    values: NDArray[np.float64]
    modes: NDArray[np.complex128]
    quasi: NDArray[np.float64]
    vectors: NDArray[np.complex128]

    @property
    def nbytes(self) -> int:
        """Total bytes of the arrays."""
        return sum(array.nbytes for array in vars(self).values())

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

        The store bounds payload bytes. Supply the model's complete photon grid,
        retained state count and bare frequency in GHz for the current key. The
        snapshot may stop at any node of that grid.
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
                data = cls._read(archive, states)
        except (
            BadZipFile,
            EOFError,
            ValueError,
            OSError,
            NotImplementedError,
            OverflowError,
        ):
            return None
        nodes = len(data.grid)
        if (
            nodes == 0
            or not np.array_equal(data.grid, grid[:nodes])
            or not data._valid(states, frequency)
        ):
            return None
        return data

    @classmethod
    def _read(cls, archive: ZipFile, states: int) -> "PhotonArrays":
        grid = _array(archive, "grid", np.float64, None)
        left = _array(archive, "left", np.intp, None)
        return cls(
            grid,
            _array(archive, "decay", np.float32, (len(grid), states, states)),
            _array(archive, "node", np.intp, left.shape),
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
        if np.any((self.node <= 0) | (self.node >= len(self.grid))):
            return False
        crossings = (
            (self.centers > 0)
            & (self.centers >= self.grid[self.node - 1])
            & (self.centers <= self.grid[self.node])
            & (self.gaps > 0)
            & (self.slopes > 0)
        )
        return bool(
            pairs.all()
            and np.all(np.diff(self.node) >= 0)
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
