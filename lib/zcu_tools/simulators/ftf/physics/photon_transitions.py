"""Extra photon-induced transition rates in a fixed FTF DC basis."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from zcu_tools.simulate.adc import jump_transfer
from zcu_tools.simulate.baths import H_OVER_K, BathSource, PurcellLoss, bath_spectrum
from zcu_tools.simulate.numeric_cache import NumericCache

from ._photon_storage import (
    PhotonArrays,
    PhotonNumerics,
    current_photon_runtime,
    photon_point_key,
    table_key,
)
from .model import JointModel
from .parameters import Resonator

RealArray = NDArray[np.float64]
Matrix = NDArray[np.complex128]
IndexArray = NDArray[np.intp]

PHOTON_LIMIT = 1000.0
PHOTON_CEILINGS = (4.0, 16.0, 64.0, 256.0, PHOTON_LIMIT)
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


def _current_numerics() -> PhotonNumerics:
    return PhotonNumerics(
        (
            _AMPLITUDE_STEP,
            _PADDING_SIGMAS,
            PHOTON_LIMIT,
            _PERIOD_STEPS,
            np.dtype(np.float32).itemsize,
            np.dtype(np.float64).itemsize,
        ),
        current_photon_runtime(),
    )


def _amplitude_grid(max_photons: float) -> RealArray:
    padded = max_photons + _PADDING_SIGMAS * np.sqrt(max_photons)
    steps = int(np.ceil(np.sqrt(min(padded, PHOTON_LIMIT)) / _AMPLITUDE_STEP))
    return np.minimum(np.arange(steps + 1) * _AMPLITUDE_STEP, np.sqrt(PHOTON_LIMIT))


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
class _FloquetEnd:
    quasienergies: RealArray
    vectors: Matrix


@dataclass(frozen=True)
class _FloquetSweep:
    """Quasienergy branches followed from vacuum, and a path for their micromotion."""

    drive: _FloquetDrive
    amplitudes: RealArray
    path: Matrix
    quasienergies: RealArray
    vectors: Matrix

    @classmethod
    def build(
        cls, drive: _FloquetDrive, amplitudes: RealArray, anchor: _FloquetEnd | None
    ) -> "_FloquetSweep":
        # The first node is either vacuum or the endpoint of the retained
        # prefix. Its path is unused; only new nodes need propagation.
        path = drive.propagate(amplitudes[1:], keep_path=True)
        eigenvalues, suffix = np.linalg.eig(path[-1])
        shape = (len(amplitudes), len(drive.energies))
        quasi = np.empty(shape)
        vectors = np.empty((*shape, shape[-1]), dtype=np.complex128)
        quasi[1:] = -np.angle(eigenvalues) * drive.frequency / (2 * np.pi)
        vectors[1:] = suffix
        if anchor is None:
            # At zero drive use the DC labels even if Floquet replicas coincide.
            vectors[0] = np.eye(shape[-1])
            quasi[0] = drive.wrap(drive.energies)
        else:
            quasi[0], vectors[0] = anchor.quasienergies, anchor.vectors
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
            left[keep], right[keep], crossing_x[keep] ** 2, gaps[keep], slopes[keep]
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

    left: IndexArray
    right: IndexArray
    centers: RealArray
    gaps: RealArray
    slopes: RealArray

    def merged(self, suffix: "_Crossings") -> "_Crossings":
        """Append crossings in photon order, including the first new interval."""
        return _Crossings(
            np.concatenate((self.left, suffix.left)),
            np.concatenate((self.right, suffix.right)),
            np.concatenate((self.centers, suffix.centers)),
            np.concatenate((self.gaps, suffix.gaps)),
            np.concatenate((self.slopes, suffix.slopes)),
        )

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
    """Conditioned photon trajectory and its linear interpolation coordinates."""

    photons: RealArray
    durations_ns: RealArray
    low: IndexArray
    fraction: RealArray

    def integrated_decay(self, table: NDArray[np.float32]) -> RealArray:
        """Accumulate dwell time per [node, source] before applying decay rows."""
        nodes, states, _ = table.shape
        points = len(self.photons)
        point_offset = (np.arange(points) * nodes * states)[:, None, None]
        key = point_offset + self.low * states + np.arange(states)
        upper_dwell = self.durations_ns[..., None] * self.fraction
        lower = np.bincount(
            key.ravel(),
            weights=(self.durations_ns[..., None] - upper_dwell).ravel(),
            minlength=points * nodes * states,
        )
        upper = np.bincount(
            (key + states).ravel(),
            weights=upper_dwell.ravel(),
            minlength=points * nodes * states,
        )
        dwell = (lower + upper).reshape(points, nodes, states)
        return np.einsum("pgs,gst->pst", dwell, table)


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


class PhotonNumericsMismatch(ValueError):
    """A lower photon tier was built under different numerical settings."""


class PhotonTransitions:
    """Build the extra transition table for one cavity and one retained FTF DC model.

    `joint` supplies the fixed DC basis and base losses. `resonators` is the pair
    in physical order; `cavity` is its zero-based index. `max_photons` is the
    nonnegative finite expected mean photon ceiling. The grid pads it by five
    photon-count standard deviations, capped at 1000. The table is independent
    of the phase of the cavity field. Invalid index or ceiling raises ValueError.
    """

    def __init__(
        self,
        joint: JointModel,
        resonators: tuple[Resonator, Resonator],
        cavity: int,
        max_photons: float,
    ) -> None:
        if cavity not in (0, 1) or not np.isfinite(max_photons) or max_photons < 0:
            raise ValueError(
                "expected cavity index 0 or 1 and a finite nonnegative photon ceiling"
            )
        self._build(joint, resonators, cavity, max_photons, None)

    def _build(
        self,
        joint: JointModel,
        resonators: tuple[Resonator, Resonator],
        cavity: int,
        max_photons: float,
        prefix: "PhotonTransitions | None",
    ) -> None:
        self._inputs = (photon_point_key(joint, resonators), cavity)
        self._numerics = _current_numerics()
        if prefix is not None and prefix._numerics != self._numerics:
            raise PhotonNumericsMismatch("prefix requires identical numerical settings")
        self._max_photons = max_photons
        amplitudes = _amplitude_grid(max_photons)
        self._photon_grid = _photon_grid(amplitudes)
        if prefix is None:
            energy, vectors = joint.eigensystem(joint.dc_flux)
            (coupling,) = joint.readout_couplings_ghz(
                resonators[cavity].charge_coefficients_ghz
            )
            values, modes = np.linalg.eigh(vectors.conj().T @ coupling @ vectors)
            self._drive = _FloquetDrive(
                energy - energy[0], resonators[cavity].frequency_ghz, values, modes
            )
            start, anchor = 0, None
        else:
            self._drive = prefix._drive
            start, anchor = len(prefix._photon_grid) - 1, prefix._end
        self._states = len(self._drive.energies)
        sweep = _FloquetSweep.build(self._drive, amplitudes[start:], anchor)
        self._end = _FloquetEnd(
            sweep.quasienergies[-1].copy(), sweep.vectors[-1].copy()
        )
        crossings = sweep.crossings()
        decay = _extra_decay(
            sweep,
            joint.dc_bath_sources(resonators),
            joint.temperature_k,
            joint.readout_rates_per_ns(resonators),
        )
        self._crossings = (
            crossings if prefix is None else prefix._crossings.merged(crossings)
        )
        self._decay = (
            decay if prefix is None else np.concatenate((prefix._decay, decay[1:]))
        )

    @classmethod
    def cached(
        cls,
        joint: JointModel,
        resonators: tuple[Resonator, Resonator],
        cavity: int,
        ceiling: float,
        *,
        prefix: "PhotonTransitions | None" = None,
    ) -> "PhotonTransitions":
        """Load or build the exact fixed-loss table for one DC point and cavity.

        Use the constructor's physical inputs and a tier of 4, 16, 64, 256 or
        1000 mean photons. Only that tier is read. On a miss, extend the optional
        lower tier for these inputs or build directly, then publish the result.
        A bad cavity, tier or incompatible prefix raises ValueError even on a hit.
        Invalid cache settings raise ValueError. Unavailable or damaged storage
        never replaces the numerical result with an error or an approximate hit.
        """
        if cavity not in (0, 1) or ceiling not in PHOTON_CEILINGS:
            raise ValueError("expected cavity 0 or 1 and a supported photon tier")
        point = photon_point_key(joint, resonators)
        inputs = (point, cavity)
        if prefix is not None and (
            prefix._inputs != inputs
            or prefix._max_photons not in PHOTON_CEILINGS
            or prefix._max_photons >= ceiling
        ):
            raise ValueError(
                "prefix must have identical inputs and a lower photon tier"
            )

        numerics = _current_numerics()
        if prefix is not None and prefix._numerics != numerics:
            raise PhotonNumericsMismatch("prefix requires identical numerical settings")
        # Bump for changes to crossing rules, sideband sources, integrator or NPZ.
        store = NumericCache("ftf.mist", version=3)
        key = table_key(joint, point, cavity, ceiling, numerics)
        payload = store.get(key)
        if payload is not None:
            energy, _ = joint.eigensystem(joint.dc_flux)
            frequency = resonators[cavity].frequency_ghz
            data = PhotonArrays.decode(
                payload, _photon_grid(_amplitude_grid(ceiling)), len(energy), frequency
            )
            if data is not None:
                table = cls.__new__(cls)
                table._inputs = inputs
                table._numerics = numerics
                table._max_photons = ceiling
                table._states = len(energy)
                table._photon_grid = data.grid
                table._drive = _FloquetDrive(
                    energy - energy[0], frequency, data.values, data.modes
                )
                table._end = _FloquetEnd(data.quasi, data.vectors)
                table._crossings = _Crossings(
                    data.left, data.right, data.centers, data.gaps, data.slopes
                )
                table._decay = data.decay
                return table

        table = (
            cls(joint, resonators, cavity, ceiling)
            if prefix is None
            else prefix.extended(joint, resonators, cavity, ceiling)
        )
        if table._numerics == numerics:
            store.put(key, table._snapshot().encode())
        return table

    def _snapshot(self) -> PhotonArrays:
        crossings = self._crossings
        return PhotonArrays(
            self._photon_grid,
            self._decay,
            crossings.left,
            crossings.right,
            crossings.centers,
            crossings.gaps,
            crossings.slopes,
            self._drive.coupling_eigenvalues,
            self._drive.coupling_eigenvectors,
            self._end.quasienergies,
            self._end.vectors,
        )

    def extended(
        self,
        joint: JointModel,
        resonators: tuple[Resonator, Resonator],
        cavity: int,
        max_photons: float,
    ) -> "PhotonTransitions":
        """Build a higher cache tier for the same DC model and physical cavity.

        The returned table shares the drive and copies prefix rows; this table
        is unchanged. A different cavity, resonator pair, circuit parameters,
        DC flux, projected basis or temperature raises ValueError. A nonfinite
        ceiling, a ceiling above 1000 photons, or one that does not extend the
        existing padded grid also raises ValueError. Changed numerical
        settings (such as BLAS threads) raise PhotonNumericsMismatch.
        """
        if (photon_point_key(joint, resonators), cavity) != self._inputs:
            raise ValueError("extension requires identical DC and cavity inputs")
        if (
            not np.isfinite(max_photons)
            or not self._max_photons < max_photons <= PHOTON_LIMIT
            or len(_amplitude_grid(max_photons)) <= len(self._photon_grid)
        ):
            raise ValueError(
                "extension must add photon grid points within the table limit"
            )
        extended = PhotonTransitions.__new__(PhotonTransitions)
        extended._build(joint, resonators, cavity, max_photons, self)
        return extended

    def transfer(self, photons: RealArray, durations_ns: RealArray) -> RealArray:
        """Return additional transition probabilities [initial state, final state].

        `photons` is (segments, DC states), the mean driven photon count for
        each possible state's field. `durations_ns` is (segments,) in ns. Both
        must be finite and nonnegative. A count beyond the padded grid raises
        ValueError unless the grid reaches 1000, above which only the endpoint
        decay applies. Zero accumulated rates give an exact identity matrix.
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

        Invalid shapes or values, counts outside a short table's padded range,
        and nonfinite integrated rates raise ValueError. If the table reaches
        1000 photons, above that number only its endpoint decay applies.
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
        """
        photons = np.asarray(photons, dtype=np.float64)
        durations_ns = np.asarray(durations_ns, dtype=np.float64)
        if (
            durations_ns.ndim != 2
            or photons.shape != (*durations_ns.shape, self._states)
            or not np.isfinite(photons).all()
            or not np.isfinite(durations_ns).all()
            or np.any(photons < 0)
            or np.any(durations_ns < 0)
        ):
            raise ValueError(
                "expected nonnegative finite photons (segments, states) and durations (segments,)"
            )
        peak = float(photons.max(initial=0))
        grid = self._photon_grid
        if min(peak, PHOTON_LIMIT) > grid[-1]:
            raise ValueError("photon count exceeds the padded transition table")
        if peak == 0 or not np.any(durations_ns):
            return np.zeros((len(photons), self._states, self._states))
        # The tabulated decay is even in drive amplitude. Interpolate in
        # photons so that the first interval has the quadratic weak-drive limit.
        positions = np.minimum(photons, PHOTON_LIMIT)
        high = np.clip(np.searchsorted(grid, positions), 1, len(grid) - 1)
        low = high - 1
        fraction = (positions - grid[low]) / (grid[high] - grid[low])
        trace = _RateTrace(photons, durations_ns, low, fraction)
        integrated = trace.integrated_decay(self._decay)
        if len(self._crossings.left):
            for p, row in enumerate(integrated):
                # Trailing padding must not change the quadrature reduction.
                widths = np.trim_zeros(durations_ns[p], trim="b")
                end = len(widths)
                self._crossings.add_integrated(
                    _RateTrace(
                        photons[p, :end], widths, low[p, :end], fraction[p, :end]
                    ),
                    self._decay,
                    row,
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
