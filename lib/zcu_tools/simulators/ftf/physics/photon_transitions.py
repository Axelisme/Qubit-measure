"""Extra photon-induced transition rates in a fixed FTF DC basis."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment

from zcu_tools.simulate.baths import BathSource, bath_spectrum

from .model import JointModel
from .parameters import Resonator

RealArray = NDArray[np.float64]
Matrix = NDArray[np.complex128]
IndexArray = NDArray[np.intp]

_PHOTON_LIMIT = 1000.0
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


def _amplitude_grid(max_photons: float) -> RealArray:
    padded = max_photons + 5 * np.sqrt(max_photons)
    steps = int(np.ceil(np.sqrt(min(padded, _PHOTON_LIMIT)) / _AMPLITUDE_STEP))
    return np.minimum(np.arange(steps + 1) * _AMPLITUDE_STEP, np.sqrt(_PHOTON_LIMIT))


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
    """Quasienergy branches followed from vacuum, and a path for their micromotion."""

    drive: _FloquetDrive
    amplitudes: RealArray
    path: Matrix
    quasienergies: RealArray
    vectors: Matrix

    @classmethod
    def build(cls, drive: _FloquetDrive, amplitudes: RealArray) -> "_FloquetSweep":
        path = drive.propagate(amplitudes, keep_path=True)
        eigenvalues, vectors = np.linalg.eig(path[-1])
        quasi = -np.angle(eigenvalues) * drive.frequency / (2 * np.pi)
        # At zero drive use the DC labels even if two Floquet replicas coincide.
        vectors[0] = np.eye(len(drive.energies))
        quasi[0] = drive.wrap(drive.energies)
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
        bounded = np.minimum(n, _PHOTON_LIMIT)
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
        exchange[(n == 0) | (n > _PHOTON_LIMIT)] = 0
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
    modes = (sweep.path[:-1, 1:] @ sweep.vectors[None, 1:]) * phase[:, :, None, :]
    adjoint = modes.conj().swapaxes(-1, -2)
    harmonics = np.fft.fftfreq(_PERIOD_STEPS, 1 / _PERIOD_STEPS)
    signed_gaps = quasi[:, None, :] - quasi[:, :, None]  # [node, target, source]
    sidebands = (
        signed_gaps[None] - harmonics[:, None, None, None] * sweep.drive.frequency
    )
    n = len(sweep.drive.energies)
    rates = np.zeros((len(sweep.amplitudes), n, n))
    off_diagonal = ~np.eye(n, dtype=bool)
    for source in sources:
        fourier = (
            np.fft.fft(adjoint @ (source.matrix_elements @ modes), axis=0)
            / _PERIOD_STEPS
        )
        power = np.abs(fourier) ** 2
        # Frequencies that coincide exactly have no secular rate; crossing
        # exchange owns zero-frequency terms. Discard FFT roundoff as well.
        keep = off_diagonal & (sidebands != 0) & (power > 1e-12 * power.max(initial=0))
        sideband_rates = np.zeros_like(power)
        sideband_rates[keep] = power[keep] * bath_spectrum(
            sidebands[keep], temperature, source.channel
        )
        rates[1:] += sideband_rates.sum(axis=0)
    rates[1:] = np.maximum(rates[1:] - vacuum_rates, 0)
    return np.ascontiguousarray(rates.swapaxes(1, 2), dtype=np.float32)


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
        amplitudes = _amplitude_grid(max_photons)
        self._photon_grid = amplitudes**2
        if amplitudes[-1] == np.sqrt(_PHOTON_LIMIT):
            self._photon_grid[-1] = _PHOTON_LIMIT
        energy, vectors = joint.eigensystem(joint.dc_flux)
        self._states = len(energy)
        (coupling,) = joint.readout_couplings_ghz(
            resonators[cavity].charge_coefficients_ghz
        )
        values, modes = np.linalg.eigh(vectors.conj().T @ coupling @ vectors)
        drive = _FloquetDrive(
            energy - energy[0], resonators[cavity].frequency_ghz, values, modes
        )
        sweep = _FloquetSweep.build(drive, amplitudes)
        self._crossings = sweep.crossings()
        self._decay = _extra_decay(
            sweep,
            joint.dc_bath_sources(resonators),
            joint.temperature_k,
            joint.readout_rates_per_ns(resonators),
        )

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
        photons = np.asarray(photons, dtype=np.float64)
        durations_ns = np.asarray(durations_ns, dtype=np.float64)
        if (
            durations_ns.ndim != 1
            or photons.shape != (len(durations_ns), self._states)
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
        if min(peak, _PHOTON_LIMIT) > grid[-1]:
            raise ValueError("photon count exceeds the padded transition table")
        if peak == 0 or not np.any(durations_ns):
            return np.zeros((self._states, self._states))
        # The tabulated decay is even in drive amplitude. Interpolate in
        # photons so that the first interval has the quadratic weak-drive limit.
        positions = np.minimum(photons, _PHOTON_LIMIT)
        high = np.clip(np.searchsorted(grid, positions), 1, len(grid) - 1)
        low = high - 1
        fraction = (positions - grid[low]) / (grid[high] - grid[low])
        trace = _RateTrace(photons, durations_ns, low, fraction)
        integrated = trace.integrated_decay(self._decay)
        self._crossings.add_integrated(trace, self._decay, integrated)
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
    if (
        rates.ndim != 2
        or not len(rates)
        or rates.shape[0] != rates.shape[1]
        or not np.isfinite(rates).all()
        or np.any(rates < 0)
        or np.any(rates.diagonal() != 0)
    ):
        raise ValueError(
            "integrated rates must be finite, nonnegative and square with zero diagonal"
        )
    if not np.any(rates):
        return np.eye(len(rates))
    outgoing = rates.sum(axis=1)
    if not np.isfinite(outgoing).all():
        raise ValueError("integrated outgoing rates must be finite")
    generator = rates - np.diag(outgoing)
    transfer = np.asarray(expm(generator), dtype=np.float64)
    if not np.isfinite(transfer).all() or np.any(transfer < -1e-12):
        raise ValueError("photon-induced generator produced invalid probabilities")
    transfer = np.maximum(transfer, 0)
    row_totals = transfer.sum(axis=1, keepdims=True)
    if np.any(row_totals == 0):
        raise ValueError("photon-induced generator produced an empty probability row")
    return transfer / row_totals
