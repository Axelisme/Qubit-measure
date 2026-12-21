"""FTF physical inputs and cache policy for photon-induced transitions."""

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.numeric_cache import NumericCache
from zcu_tools.simulate.photon_transitions import (
    GRID_AND_PRECISION,
    PhotonModel,
    PhotonTable,
)
from zcu_tools.simulate.photon_transitions import (
    PHOTON_LIMIT as PHOTON_LIMIT,
)
from zcu_tools.simulate.photon_transitions import (
    transfer_from_rates as transfer_from_rates,
)

from ._photon_storage import (
    PhotonNumerics,
    current_photon_runtime,
    photon_point_key,
    table_key,
)
from .model import JointModel
from .parameters import Resonator

RealArray = NDArray[np.float64]
PHOTON_CEILINGS = (4.0, 16.0, 64.0, 256.0, PHOTON_LIMIT)


def _current_numerics() -> PhotonNumerics:
    return PhotonNumerics(GRID_AND_PRECISION, current_photon_runtime())


def _model(
    joint: JointModel, resonators: tuple[Resonator, Resonator], cavity: int
) -> PhotonModel:
    if cavity not in (0, 1):
        raise ValueError("expected cavity index 0 or 1")
    energy, vectors = joint.eigensystem(joint.dc_flux)
    resonator = resonators[cavity]
    (coupling,) = joint.readout_couplings_ghz(resonator.charge_coefficients_ghz)
    return PhotonModel(
        energies_ghz=energy,
        frequency_ghz=resonator.frequency_ghz,
        coupling_ghz=vectors.conj().T @ coupling @ vectors,
        sources=joint.dc_bath_sources(resonators),
        temperature_k=joint.temperature_k,
        vacuum_rates_per_ns=joint.readout_rates_per_ns(resonators),
    )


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
        self._numerics = _current_numerics()
        self._table = PhotonTable(_model(joint, resonators, cavity), max_photons)
        self._inputs = (photon_point_key(joint, resonators), cavity)
        self._max_photons = max_photons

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
        model = _model(joint, resonators, cavity)
        key = table_key(joint, model, point, cavity, ceiling, numerics)
        payload = store.get(key)
        table = (
            PhotonTable.decode(payload, model, ceiling) if payload is not None else None
        )
        if table is None:
            table = (
                PhotonTable(model, ceiling)
                if prefix is None
                else prefix._table.extended(ceiling)
            )
            if _current_numerics() == numerics:
                store.put(key, table.encode())
        result = cls.__new__(cls)
        result._inputs = inputs
        result._numerics = numerics
        result._max_photons = ceiling
        result._table = table
        return result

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
        if self._numerics != _current_numerics():
            raise PhotonNumericsMismatch("prefix requires identical numerical settings")
        extended = PhotonTransitions.__new__(PhotonTransitions)
        extended._inputs = self._inputs
        extended._numerics = self._numerics
        extended._max_photons = max_photons
        extended._table = self._table.extended(max_photons)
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
        return self._table.transfer(photons, durations_ns)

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
        return self._table.integrated_rates(photons, durations_ns)

    def integrated_rates_batch(
        self, photons: RealArray, durations_ns: RealArray
    ) -> RealArray:
        """Integrate independent (point, segment, state) traces on this table.

        Supply one nonnegative ns width per point and segment. The per-point
        inputs, result and errors have the same contract as integrated_rates.
        """
        return self._table.integrated_rates_batch(photons, durations_ns)
