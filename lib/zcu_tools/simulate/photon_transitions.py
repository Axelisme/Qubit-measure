"""Photon-induced transitions in a fixed DC energy basis."""

import json
from dataclasses import astuple, dataclass
from functools import cached_property
from hashlib import sha256
from platform import machine

import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from threadpoolctl import ThreadpoolController

from zcu_tools.simulate.adc import jump_transfer
from zcu_tools.simulate.baths import H_OVER_K, BathSource, PurcellLoss, bath_spectrum

from ._photon_arrays import PhotonArrays
from .numeric_cache import NumericCache

RealArray = NDArray[np.float64]
Matrix = NDArray[np.complex128]
IndexArray = NDArray[np.intp]

PHOTON_LIMIT = 1000.0
PHOTON_TABLE_VERSION = 4
"""Version of rows on disk. Older rows are never read again after it changes.

Raise it with any change to the crossing rules, bath spectra, sideband cutoffs,
propagation steps or NPZ format. The key already covers grid and library settings.
"""
_PADDING_SIGMAS = 5.0
_AMPLITUDE_STEP = 0.5  # sqrt(n) has approximately constant shot-noise spread.
_PERIOD_STEPS = 12
_SUZUKI_WEIGHT = 1 / (4 - 4 ** (1 / 3))
_SUZUKI = (
    _SUZUKI_WEIGHT,
    _SUZUKI_WEIGHT,
    1 - 4 * _SUZUKI_WEIGHT,
    _SUZUKI_WEIGHT,
    _SUZUKI_WEIGHT,
)

# Keep the library handles: scanning for them costs 100 times one query. Only
# NumPy and SciPy take part here, and this module has already loaded both.
_BLAS = ThreadpoolController().select(user_api="blas")

_GRID_AND_PRECISION = (
    _AMPLITUDE_STEP,
    _PADDING_SIGMAS,
    PHOTON_LIMIT,
    _PERIOD_STEPS,
    np.dtype(np.float32).itemsize,
    np.dtype(np.float64).itemsize,
)


@dataclass(frozen=True, eq=False)
class PhotonModel:
    """Physical inputs for one cavity in a common DC energy basis.

    Keep all arrays unchanged while using the table. Energies are ordered
    from low to high. Coupling and bath operators are Hermitian in that
    order. Vacuum rates include every source, including Purcell, exactly
    once. Invalid dimensions, nonfinite values or invalid scales raise ValueError.
    """

    energies_ghz: RealArray
    """Retained energy levels in GHz, with arbitrary common offset."""
    frequency_ghz: float
    """Positive bare cavity frequency in GHz."""
    coupling_ghz: Matrix
    """Cavity coupling operator in GHz, before multiplying by field amplitude."""
    sources: tuple[BathSource, ...]
    """Independent baths in the same basis as the coupling operator."""
    temperature_k: float
    """Common nonnegative bath temperature in kelvin."""
    vacuum_rates_per_ns: RealArray
    """Undriven transition rates [target, source] in 1/ns with zero diagonal."""

    single_flux_phi0: float | None = None
    """DC bias in flux quanta for one fluxonium; None for a joint model."""

    def __post_init__(self) -> None:
        if self.single_flux_phi0 is not None and not np.isfinite(self.single_flux_phi0):
            raise ValueError("expected finite single fluxonium bias")
        energies = self.energies_ghz
        if (
            energies.ndim != 1
            or not energies.size
            or not np.isfinite(energies).all()
            or np.any(np.diff(energies) < 0)
        ):
            raise ValueError("expected ordered finite DC energies")
        if (
            not np.isfinite(self.frequency_ghz)
            or self.frequency_ghz <= 0
            or not np.isfinite(self.temperature_k)
            or self.temperature_k < 0
        ):
            raise ValueError(
                "expected positive cavity frequency and nonnegative temperature"
            )
        shape = (len(energies), len(energies))
        for op in (
            self.coupling_ghz,
            *(source.matrix_elements for source in self.sources),
        ):
            if (
                op.shape != shape
                or not np.isfinite(op).all()
                or not np.allclose(op, op.conj().T, atol=1e-12, rtol=0)
            ):
                raise ValueError(
                    "expected finite Hermitian operators in DC energy order"
                )
        rates = self.vacuum_rates_per_ns
        if (
            rates.shape != shape
            or not np.isfinite(rates).all()
            or np.any(rates < 0)
            or np.any(rates.diagonal())
        ):
            raise ValueError(
                "expected nonnegative DC transition rates with zero diagonal"
            )

    @cached_property
    def content_key(self) -> bytes:
        """SHA-256 of every exact input. Models with equal keys share one table."""
        flux = self.single_flux_phi0
        scalars = (
            float(self.frequency_ghz),
            float(self.temperature_k),
            None if flux is None else float(flux),
            [
                (type(source.channel).__name__, *map(float, astuple(source.channel)))
                for source in self.sources
            ],
        )
        digest = sha256(repr(scalars).encode())
        for array in (
            self.energies_ghz,
            self.coupling_ghz,
            self.vacuum_rates_per_ns,
            *(source.matrix_elements for source in self.sources),
        ):
            digest.update(f"{array.dtype.str}{array.shape}".encode())
            digest.update(array.tobytes())
        return digest.digest()


def _amplitudes(model: PhotonModel) -> RealArray:
    """Return every grid node of this model in sqrt(photons), from vacuum up."""
    flux = model.single_flux_phi0
    if flux is None:
        step = _AMPLITUDE_STEP
    elif abs(flux - round(flux)) < 0.25:
        # Near integer flux, narrow crossings already occur below one photon.
        step = 0.025
    else:
        # Resolve narrow Purcell sidebands as the field rises and rings down.
        step = 0.125
    limit = np.sqrt(PHOTON_LIMIT)
    return np.minimum(np.arange(int(np.ceil(limit / step)) + 1) * step, limit)


def _node_count(amplitudes: RealArray, peak: float) -> int:
    """Count the nodes from vacuum past a peak mean and its padding."""
    padded = min(peak + _PADDING_SIGMAS * np.sqrt(peak), PHOTON_LIMIT)
    return int(np.searchsorted(amplitudes, np.sqrt(padded))) + 1


def _photon_grid(amplitudes: RealArray) -> RealArray:
    grid = amplitudes**2
    if amplitudes[-1] == np.sqrt(PHOTON_LIMIT):
        grid[-1] = PHOTON_LIMIT
    return grid


@dataclass(frozen=True)
class _FloquetDrive:
    """One bare cavity tone and its Hamiltonian in DC energy coordinates."""

    energies: RealArray
    frequency: float
    coupling_eigenvalues: RealArray
    coupling_eigenvectors: Matrix

    def wrap(self, difference: RealArray) -> RealArray:
        return (difference + self.frequency / 2) % self.frequency - self.frequency / 2

    def propagate(self, amplitudes: RealArray, *, keep_path: bool) -> Matrix:
        """Fourth-order split propagation over one carrier period for each amplitude."""
        n = len(self.energies)
        shape = (len(amplitudes), n, n)
        path = np.empty((_PERIOD_STEPS + 1 if keep_path else 1, *shape), dtype=complex)
        period_step = 1 / (self.frequency * _PERIOD_STEPS)
        eigenvectors = self.coupling_eigenvectors
        adjoint = eigenvectors.conj().T
        halves = np.exp(
            -1j * np.pi * period_step * np.asarray(_SUZUKI)[:, None] * self.energies
        )
        # Stay in the coupling basis between kicks. The static half steps
        # on either side of each boundary commute and form one fixed link.
        links = adjoint @ (
            (np.roll(halves, 1, axis=0) * halves)[..., None] * eigenvectors
        )
        finish = halves[-1, :, None] * eigenvectors
        propagator = np.broadcast_to(adjoint, shape)
        t = 0.0
        for step in range(_PERIOD_STEPS):
            if keep_path:
                path[step] = finish @ propagator if step else np.eye(n)
            for i, (weight, link) in enumerate(zip(_SUZUKI, links, strict=True)):
                dt = weight * period_step
                drive = (
                    2 * np.cos(2 * np.pi * self.frequency * (t + dt / 2)) * amplitudes
                )
                kick = np.exp(
                    -2j * np.pi * dt * drive[:, None] * self.coupling_eigenvalues
                )
                if step == 0 and i == 0:
                    propagator = kick[..., None] * (adjoint * halves[0])
                else:
                    propagator = kick[..., None] * (link @ propagator)
                t += dt
        path[-1] = finish @ propagator
        return path


@dataclass(frozen=True)
class _FloquetSweep:
    """Quasienergy branches followed from a known node, and a path for their micromotion."""

    drive: _FloquetDrive
    amplitudes: RealArray
    path: Matrix
    quasienergies: RealArray
    vectors: Matrix

    @classmethod
    def build(
        cls,
        drive: _FloquetDrive,
        amplitudes: RealArray,
        start_quasienergies: RealArray,
        start_vectors: Matrix,
    ) -> "_FloquetSweep":
        # The branches at the first node are given. Its path is unused; only
        # new nodes need propagation.
        path = drive.propagate(amplitudes[1:], keep_path=True)
        eigenvalues, suffix = np.linalg.eig(path[-1])
        shape = (len(amplitudes), len(drive.energies))
        quasi = np.empty(shape)
        vectors = np.empty((*shape, shape[-1]), dtype=np.complex128)
        quasi[1:] = -np.angle(eigenvalues) * drive.frequency / (2 * np.pi)
        vectors[1:] = suffix
        quasi[0], vectors[0] = start_quasienergies, start_vectors
        for i in range(1, len(amplitudes)):
            previous = vectors[i - 1]
            _, permutation = linear_sum_assignment(
                -(np.abs(previous.conj().T @ vectors[i]) ** 2)
            )
            quasi[i] = quasi[i, permutation]
            ordered = vectors[i][:, permutation]
            phase = np.angle(np.sum(previous.conj() * ordered, axis=0))
            vectors[i] = ordered * np.exp(-1j * phase)
        return cls(drive, amplitudes, path, quasi, vectors)

    def crossings(self) -> "_Crossings":
        first, second = np.triu_indices(len(self.drive.energies), k=1)
        gap = self.drive.wrap(
            self.quasienergies[:, first] - self.quasienergies[:, second]
        )
        # Reject sign flips at the quasienergy zone boundary: they do not cross zero.
        near = np.abs(gap) < self.drive.frequency / 8
        brackets, pairs = np.nonzero(
            near[:-1] & near[1:] & ((gap[:-1] < 0) != (gap[1:] < 0))
        )
        lower, upper = gap[brackets, pairs], gap[brackets + 1, pairs]
        x0, x1 = self.amplitudes[brackets], self.amplitudes[brackets + 1]
        crossing_x = x0 + (x1 - x0) * lower / (lower - upper)
        slopes = np.abs((upper - lower) / (x1**2 - x0**2))
        left, right = first[pairs], second[pairs]
        gaps = self._avoided_gaps(brackets, left, right, crossing_x)
        # Ignore gaps indistinguishable from eigensolver roundoff on one carrier period.
        keep = (gaps > 64 * np.finfo(float).eps * self.drive.frequency) & (
            crossing_x > 0
        )
        return _Crossings(
            brackets[keep] + 1,
            left[keep],
            right[keep],
            crossing_x[keep] ** 2,
            gaps[keep],
            slopes[keep],
        )

    def _avoided_gaps(
        self,
        brackets: IndexArray,
        left: IndexArray,
        right: IndexArray,
        crossing_x: RealArray,
    ) -> RealArray:
        gaps = np.empty(len(crossing_x))
        for start in range(0, len(gaps), 64):
            subset = slice(start, start + 64)
            period = self.drive.propagate(crossing_x[subset], keep_path=False)[0]
            for i, (bracket, a, b, u) in enumerate(
                zip(brackets[subset], left[subset], right[subset], period, strict=True),
                start,
            ):
                values, modes = np.linalg.eig(u)
                centre = self.quasienergies[bracket, a]
                rel = self.drive.wrap(
                    -np.angle(values) * self.drive.frequency / (2 * np.pi) - centre
                )
                # Project the local Floquet Hamiltonian on the two continued branches.
                # The polar factor orthonormalizes their interpolated vectors.
                pair = (
                    self.vectors[bracket][:, [a, b]]
                    + self.vectors[bracket + 1][:, [a, b]]
                )
                basis, _, alignment = np.linalg.svd(pair, full_matrices=False)
                pair = basis @ alignment
                effective = (pair.conj().T @ modes * rel) @ np.linalg.solve(modes, pair)
                gaps[i] = 2 * abs(effective[0, 1])
        return gaps


@dataclass(frozen=True)
class _Crossings:
    """Narrow avoided crossings between pairs of continued states, one row per crossing."""

    node: IndexArray
    """Grid node that ends the interval holding each crossing, in increasing order."""
    left: IndexArray
    right: IndexArray
    centers: RealArray
    gaps: RealArray
    slopes: RealArray

    def add_integrated(
        self,
        trace: "_RateTrace",
        decay: NDArray[np.float32],
        integrated: RealArray,
    ) -> None:
        """Replace decay inside owned crossing windows and add directed exchange."""
        if not len(self.left):
            return
        source = np.concatenate((self.left, self.right))
        target = np.concatenate((self.right, self.left))
        strength = np.tile(np.pi**2 * self.gaps**2 / self.slopes, 2)
        centers = np.tile(self.centers, 2)
        states = integrated.shape[0]
        n = trace.photons[:, source]
        bounded = np.minimum(n, PHOTON_LIMIT)
        owned = np.abs(bounded - centers) <= 3 * np.sqrt(bounded)
        affected = np.any(owned, axis=0)
        if np.any(affected):
            pairs, crossing_pair = np.unique(
                states * source[affected] + target[affected], return_inverse=True
            )
            src, dst = np.divmod(pairs, states)
            time, crossing = np.nonzero(owned[:, affected])
            # Reintegrate only affected pairs. Masking their individual
            # bins avoids cancellation and double subtraction at overlaps.
            fraction = trace.fraction[:, src]
            selected = (1 - fraction) * decay[trace.low[:, src], src, dst]
            selected += fraction * decay[trace.low[:, src] + 1, src, dst]
            selected[time, crossing_pair[crossing]] = 0
            integrated[src, dst] = trace.durations_ns @ selected
        std = np.sqrt(np.where(n > 0, n, 1))
        exchange = (
            strength
            * np.exp(-0.5 * ((n - centers) / std) ** 2)
            / (np.sqrt(2 * np.pi) * std)
        )
        exchange[(n == 0) | (n > PHOTON_LIMIT)] = 0
        np.add.at(integrated, (source, target), trace.durations_ns @ exchange)


@dataclass(frozen=True)
class _RateTrace:
    """One conditioned photon trajectory and its linear interpolation coordinates."""

    photons: RealArray
    durations_ns: RealArray
    low: IndexArray
    fraction: RealArray

    def integrated_decay(self, table: NDArray[np.float32]) -> RealArray:
        """Accumulate dwell time per [node, source] before applying decay rows."""
        nodes, states, _ = table.shape
        key = self.low * states + np.arange(states)
        upper_dwell = self.durations_ns[:, None] * self.fraction
        lower = np.bincount(
            key.ravel(),
            weights=(self.durations_ns[:, None] - upper_dwell).ravel(),
            minlength=nodes * states,
        )
        upper = np.bincount(
            (key + states).ravel(),
            weights=upper_dwell.ravel(),
            minlength=nodes * states,
        )
        dwell = (lower + upper).reshape(nodes, states)
        return np.einsum("gs,gst->st", dwell, table)


def _extra_decay(
    sweep: _FloquetSweep,
    sources: tuple[BathSource, ...],
    temperature: float,
    vacuum_rates: RealArray,
) -> NDArray[np.float32]:
    """Calculate sideband loss rates minus vacuum in table order [node, source, target]."""
    quasi = sweep.quasienergies[1:]
    dt = 1 / (sweep.drive.frequency * _PERIOD_STEPS)
    time = np.arange(_PERIOD_STEPS) * dt
    phase = np.exp(2j * np.pi * time[:, None, None] * quasi)
    modes = (sweep.path[:-1] @ sweep.vectors[None, 1:]) * phase[:, :, None, :]
    adjoint = modes.conj().swapaxes(-1, -2)
    harmonics = np.fft.fftfreq(_PERIOD_STEPS, 1 / _PERIOD_STEPS)
    signed_gaps = quasi[:, None, :] - quasi[:, :, None]  # [node, target, source]
    sidebands = (
        signed_gaps[None] - harmonics[:, None, None, None] * sweep.drive.frequency
    )
    n = len(sweep.drive.energies)
    rates = np.zeros((len(sweep.amplitudes), n, n))
    off_diagonal = ~np.eye(n, dtype=bool)
    # Ignore absorption suppressed by more than exp(-30) by detailed balance.
    allowed = (
        off_diagonal & (sidebands != 0) & (sidebands >= -30 * temperature / H_OVER_K)
    )
    for source in sources:
        fourier = (
            np.fft.fft(adjoint @ (source.matrix_elements @ modes), axis=0)
            / _PERIOD_STEPS
        )
        power = np.abs(fourier) ** 2
        # Use a per-node cutoff so growing a table cannot alter its prefix.
        # Protect small gaps (the bath can peak there) and the narrow Purcell line.
        floor = np.where(np.abs(sidebands) < 0.02, 1e-12, 1e-6)
        if isinstance(source.channel, PurcellLoss):
            floor = 1e-12
        keep = allowed & (
            power > floor * power.max(axis=(0, 2, 3), keepdims=True, initial=0)
        )
        sideband_rates = np.zeros_like(power)
        sideband_rates[keep] = power[keep] * bath_spectrum(
            sidebands[keep], temperature, source.channel
        )
        rates[1:] += sideband_rates.sum(axis=0)
    rates[1:] = np.maximum(rates[1:] - vacuum_rates, 0)
    return np.ascontiguousarray(rates.swapaxes(1, 2), dtype=np.float32)


def _numerical_runtime() -> bytes:
    """Encode the CPU, library versions and BLAS settings that fix the last bits."""
    libraries = [
        {name: value for name, value in library.items() if name != "filepath"}
        for library in _BLAS.info()
    ]
    return json.dumps(
        (machine(), np.__version__, scipy.__version__, libraries), sort_keys=True
    ).encode()


def _vacuum_rows(model: PhotonModel) -> PhotonArrays:
    """Start the Floquet branches at zero drive, with no rates or crossings yet."""
    states = len(model.energies_ghz)
    values, modes = np.linalg.eigh(model.coupling_ghz)
    # At zero drive use the DC labels even if Floquet replicas coincide.
    drive = _FloquetDrive(
        model.energies_ghz - model.energies_ghz[0], model.frequency_ghz, values, modes
    )
    no_index, no_value = np.empty(0, dtype=np.intp), np.empty(0)
    return PhotonArrays(
        grid=np.zeros(1),
        decay=np.zeros((1, states, states), dtype=np.float32),
        node=no_index,
        left=no_index,
        right=no_index,
        centers=no_value,
        gaps=no_value,
        slopes=no_value,
        values=values,
        modes=modes,
        quasi=drive.wrap(drive.energies),
        vectors=np.eye(states, dtype=np.complex128),
    )


def _extended(model: PhotonModel, rows: PhotonArrays, nodes: int) -> PhotonArrays:
    """Continue the same Floquet branches from the last row to a longer grid."""
    start = len(rows.grid) - 1
    amplitudes = _amplitudes(model)[start:nodes]
    drive = _FloquetDrive(
        model.energies_ghz - model.energies_ghz[0],
        model.frequency_ghz,
        rows.values,
        rows.modes,
    )
    sweep = _FloquetSweep.build(drive, amplitudes, rows.quasi, rows.vectors)
    found = sweep.crossings()
    decay = _extra_decay(
        sweep, model.sources, model.temperature_k, model.vacuum_rates_per_ns
    )
    return PhotonArrays(
        grid=np.concatenate((rows.grid, _photon_grid(amplitudes[1:]))),
        decay=np.concatenate((rows.decay, decay[1:])),
        node=np.concatenate((rows.node, start + found.node)),
        left=np.concatenate((rows.left, found.left)),
        right=np.concatenate((rows.right, found.right)),
        centers=np.concatenate((rows.centers, found.centers)),
        gaps=np.concatenate((rows.gaps, found.gaps)),
        slopes=np.concatenate((rows.slopes, found.slopes)),
        values=rows.values,
        modes=rows.modes,
        quasi=sweep.quasienergies[-1].copy(),
        vectors=sweep.vectors[-1].copy(),
    )


def _integrated_rates(
    rows: PhotonArrays, nodes: int, photons: RealArray, durations_ns: RealArray
) -> RealArray:
    """Integrate one trace on the first nodes of the table, ignoring longer rows."""
    grid, decay = rows.grid[:nodes], rows.decay[:nodes]
    # The tabulated decay is even in drive amplitude. Interpolate in
    # photons so that the first interval has the quadratic weak-drive limit.
    positions = np.minimum(photons, PHOTON_LIMIT)
    high = np.clip(np.searchsorted(grid, positions), 1, nodes - 1)
    low = high - 1
    fraction = (positions - grid[low]) / (grid[high] - grid[low])
    trace = _RateTrace(photons, durations_ns, low, fraction)
    integrated = trace.integrated_decay(decay)
    found = slice(int(np.searchsorted(rows.node, nodes)))
    _Crossings(
        rows.node[found],
        rows.left[found],
        rows.right[found],
        rows.centers[found],
        rows.gaps[found],
        rows.slopes[found],
    ).add_integrated(trace, decay, integrated)
    return integrated


class PhotonTable:
    """Extra rates of one model, tabulated only as far as its reads have needed.

    Construction builds nothing. Each trace needs the grid up to its own peak
    plus five photon-count standard deviations, at most 1000 photons. The table
    grows to that node on demand, and the trace uses no longer rows. While the
    BLAS settings stay the same, its result therefore depends only on the model
    and that trace, not on earlier reads. Growth continues the same Floquet
    branches, but starts again from vacuum if those settings have changed.
    Serialize all calls.

    disk optionally keeps rows for later processes. The first trace that needs
    rows reads it, and only save() writes to it. Results never depend on it.
    """

    def __init__(self, model: PhotonModel, *, disk: NumericCache | None = None) -> None:
        self._model = model
        self.disk = disk
        """Store for later growth and save(), replaceable between calls."""
        self._rows: PhotonArrays | None = None
        self._runtime = b""
        self._saved_nodes = 0

    @property
    def nbytes(self) -> int:
        """Bytes in the model and table arrays, without Python object overhead."""
        model = self._model
        arrays = (
            model.energies_ghz,
            model.coupling_ghz,
            model.vacuum_rates_per_ns,
            *(source.matrix_elements for source in model.sources),
        )
        rows = 0 if self._rows is None else self._rows.nbytes
        return rows + sum(array.nbytes for array in arrays)

    def _covering(self, nodes: int) -> PhotonArrays:
        rows = self._rows
        if rows is not None and nodes <= len(rows.grid):
            return rows
        runtime = _numerical_runtime()
        if rows is None or runtime != self._runtime:
            # Mixed rows would make results depend on when the table grew.
            rows = self._load(runtime)
            self._saved_nodes = 0 if rows is None else len(rows.grid)
            if rows is None:
                rows = _vacuum_rows(self._model)
        if nodes > len(rows.grid):
            rows = _extended(self._model, rows, nodes)
        self._rows, self._runtime = rows, runtime
        return rows

    def _disk_key(self, runtime: bytes) -> bytes:
        settings = repr(_GRID_AND_PRECISION).encode()
        return self._model.content_key + runtime + settings

    def _load(self, runtime: bytes) -> PhotonArrays | None:
        if self.disk is None:
            return None
        payload = self.disk.get(self._disk_key(runtime))
        if payload is None:
            return None
        model = self._model
        return PhotonArrays.decode(
            payload,
            _photon_grid(_amplitudes(model)),
            len(model.energies_ghz),
            model.frequency_ghz,
        )

    def save(self) -> None:
        """Write the whole table to its disk if it has grown since the last save.

        Do nothing without a disk, or if the BLAS settings changed after the
        growth, because its rows may mix both settings. Storage errors only warn.
        """
        rows = self._rows
        if self.disk is None or rows is None or len(rows.grid) <= self._saved_nodes:
            return
        if _numerical_runtime() != self._runtime:
            return
        self.disk.put(self._disk_key(self._runtime), rows.encode())
        self._saved_nodes = len(rows.grid)

    def transfer(self, photons: RealArray, durations_ns: RealArray) -> RealArray:
        """Return additional transition probabilities [initial state, final state].

        `photons` is (segments, DC states), the mean driven photon count for
        each possible state's field. `durations_ns` is (segments,) in ns. Both
        must be finite and nonnegative, or ValueError is raised. Above 1000
        photons only the decay at 1000 applies. Zero accumulated rates give an
        exact identity matrix.
        The result exponentiates the integrated generator, approximating segment
        ordering; it does not include any bare relaxation or dephasing.
        """
        return transfer_from_rates(self.integrated_rates(photons, durations_ns))

    def integrated_rates(
        self, photons: RealArray, durations_ns: RealArray
    ) -> RealArray:
        """Return the time integral of extra rates [initial state, final state].

        `photons` is a finite nonnegative (segments, DC states) array of mean
        driven photon counts. `durations_ns` is a finite nonnegative (segments,)
        vector in ns. The result is a nonnegative, dimensionless square matrix
        with zero diagonal. Add matrices for the same states and time span to
        superpose simultaneous cavities before calling `transfer_from_rates`.

        Invalid shapes or values and nonfinite integrated rates raise ValueError.
        Above 1000 photons only the decay at 1000 applies.
        """
        return self.integrated_rates_batch(
            np.asarray(photons)[None], np.asarray(durations_ns)[None]
        )[0]

    def integrated_rates_batch(
        self, photons: RealArray, durations_ns: RealArray
    ) -> RealArray:
        """Integrate independent (point, segment, state) traces on this table.

        Supply one nonnegative ns width per point and segment. The per-point
        inputs, result and errors have the same contract as integrated_rates.
        Trailing zero-width padding and the other points do not change a result.
        """
        photons = np.asarray(photons, dtype=np.float64)
        durations_ns = np.asarray(durations_ns, dtype=np.float64)
        states = len(self._model.energies_ghz)
        if (
            durations_ns.ndim != 2
            or photons.shape != (*durations_ns.shape, states)
            or not np.isfinite(photons).all()
            or not np.isfinite(durations_ns).all()
            or np.any(photons < 0)
            or np.any(durations_ns < 0)
        ):
            raise ValueError(
                "expected nonnegative finite photons (segments, states) and durations (segments,)"
            )
        lengths = [len(np.trim_zeros(row, trim="b")) for row in durations_ns]
        peaks = [
            float(trace[:length].max(initial=0))
            for trace, length in zip(photons, lengths, strict=True)
        ]
        integrated = np.zeros((len(photons), states, states))
        if not any(peaks):
            return integrated
        amplitudes = _amplitudes(self._model)
        rows = self._covering(_node_count(amplitudes, max(peaks)))
        for point, (length, peak) in enumerate(zip(lengths, peaks, strict=True)):
            if peak:
                integrated[point] = _integrated_rates(
                    rows,
                    _node_count(amplitudes, peak),
                    photons[point, :length],
                    durations_ns[point, :length],
                )
        if not np.isfinite(integrated).all():
            raise ValueError("photon-induced rates overflowed during integration")
        return integrated


def transfer_from_rates(rates: RealArray) -> RealArray:
    """Exponentiate an integrated rate generator to get transition probabilities.

    `rates` is a nonempty square [initial state, final state] matrix of finite,
    nonnegative, dimensionless time-integrated transition rates with a zero
    diagonal. Row totals set the generator's outgoing diagonal. Returns a
    row-stochastic matrix in the same state order and does not modify `rates`.
    Invalid rates or failure to obtain finite nonnegative probabilities raise
    ValueError. All-zero rates give the exact identity matrix.
    """
    rates = np.asarray(rates, dtype=np.float64)
    transfer = jump_transfer(rates.T, 1.0)
    if not np.isfinite(transfer).all():
        raise ValueError("photon-induced generator produced invalid probabilities")
    return transfer


def apply_to_density(
    density: NDArray[np.complex128], transfer: NDArray[np.float64] | None
) -> NDArray[np.complex128]:
    """Apply a population kick to one DC density, preserving trace and positivity.

    An identity (None) returns the original density without arithmetic. For a
    nonidentity kick, the diagonal stay operator preserves surviving coherence;
    the remaining Kraus operators are incoherent single-state jumps.
    """
    if transfer is None:
        return density
    stay = np.sqrt(transfer.diagonal())
    output = stay[:, None] * density * stay[None, :]
    np.fill_diagonal(output, density.diagonal().real @ transfer)
    return output
